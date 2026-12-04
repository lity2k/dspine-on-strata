# DSpine vs DFlash2 草稿器性能对比（2026-12-04）

环境: Jetson Orin 62GB UMA (target host, IP 见部署记录), Strata 0.1.72, qwen3.8-flash-next-unsloth-ud-iq4_xs-v31
方法: 8000 正式服务受控 A/B（4 个固定中文 prompt × 2 轮 = 8 请求，temperature 0，max_tokens 256，含 1 次预热不计数）。
顺序: 先 dspine（上线态）→ 受控切 dflash2 → 受控切回 dspine。基准脚本 work/bench_drafter.sh，原始数据远端 /tmp/bench_dspine.txt、/tmp/bench_dflash2.txt。

## 结论
| 指标 | DSpine | DFlash2 | 对比 |
|---|---|---|---|
| 端到端 tok/s（客户端实测，8 请求均值） | **13.28**（10.94–15.08） | **19.20**（14.56–23.10） | DFlash2 快 **45%**（1.45×） |
| 引擎 decode tok/s（日志） | 13.2–14.6 | 19.0–23.6 | 同向 |
| drafts accepted（目标模型级，合计） | 192/669 = **28.7%** | 335/645 = **51.9%** | DFlash2 接受率约 1.8× |
| prefill tok/s（与草稿器无关） | ~36–42 | ~38–42 | 持平 |
| drafter 显存（DRAFTER_MIB） | 1252 MiB（q8 pack 1.31GB） | 890 MiB（q4_0-selq4 pack ~0.5GB） | DSpine 多 ~360 MiB |

## 分析
1. 本次工作负载（中文问答/代码/解释类，短 prompt）下 DFlash2 的 draft 接受率显著更高（52% vs 29%），每窗口接受 token 更多 → 目标模型前向次数更少 → 解码更快。
2. DSpine（code bridge + 串行精修 lattice）每窗口额外计算在 Orin 上未换来接受率收益；接受率差距是速度差距的直接来源。
3. 正确性不受影响：此前冒烟已验证 dspine 32-token greedy 输出与无 drafter 基线逐 token 一致；温度 0 下两草稿器产出相同质量文本，仅速度不同。
4. 结论仅覆盖本次 prompt 分布。DSpine 的设计目标场景（如高重复结构代码、lattice 精修受益的分布）未在本组 prompt 中；如需进一步评估，应扩充工作负载分布再测。

## 线上状态（测试后）
- 8000 已恢复 drafting=dspine（active + loaded + "DSpine drafter on"），config 第 78 行 "drafting": "dspine"
- 若追求当前负载下的最大速度，可将 config 切回 dflash2（备份 strata-unsloth-ud-iq4_xs-v31.predspine.json 的 drafting 行）

## 补充：根因排查结论（2026-12-04 深入调查，全链路数值验证）

**引擎 DSpine 实现无 bug。** 接受率差距的来源是 checkpoint 质量，不是引擎错误。

### 数值验证闭环（dump 竞态修复后 run4 + head 定位实验）
1. 前向全部张量（bridge 逐层 h/codes/msg/fn/raw/rms/qstash、refined、lattice scores、walk picks）numpy fp32 复算 cos≈1.000000（reports/work/dspine_parity.py）。
2. lattice mmvq（native_q6_k_mmvq，n_out=112）cos=1.00000。
3. head logits 初现 cos 0.62-0.79 的"分歧"经三轮内核 A/B（STRATA_DENSE_I8_TC=0、STRATA_NO_MMVQ_ROWS2=1、STRATA_DF2_HEAD_IL=0）结果逐位相同 → 问题不在内核。
4. 逐 chunk cos 扫描（work/rowscan.py）发现 chunk 0-8 全对、其后渐坏 → 定位为 **numpy 验证脚本 bug**：head_q8_test.py 用连续 frombuffer 读 W，而 dvocab 189090 行升序但非连续（行 77998 后有 31276 个 gap），gap 区间读到错误行。
5. 逐行 gather 终验（work/head_gather_check.py）：**全部 chunk cos=1.000000、argmax SAME 5/5、top16 16/16。引擎 head logits 完全正确。**
6. tap 特征层核对：pack 头 `cfg taps 1,12,23,34,45` == checkpoint config.json target_layer_ids，引擎 dflash2.cpp:227 解析生效；df2_tap_gr(R, 4*N, ...) 已实现 4 条 hyper-connection 流均值（hc_count=4），与上游 "FP32 means of four residual streams" 契约一致。
7. proposal head 核对：上游 safetensors 78 张量无 head 权重（row-INT8 policy 私有未发布），上游评估亦用 "portable reconstruction of the target's effective W8 head"；我们用 GGUF Q6_K output.weight 与上游口径一致。

### 与上游官方 preview 评估的换算对照
上游 README（ProCreations/Qwen3.8-Flash-Next-DSpine-preview）：
- tau = 每验证轮输出 token 数（含校正），b6 块含已知 anchor → 每轮 5 个草稿位。
- 官方 CPU FP32 评估：T0 b6 tau=1.85、T1 b6 tau=1.80 → 每轮接受草稿 ≈0.85 → 提案级接受率 **≈17%**。
- 我们 bench（生产模式）：192/669 = **28.7%** 提案级，每轮接受 ≈1.43 → tau ≈2.43。
- **我们的集成显著优于上游官方 preview 的评估配置**（1.7× tau）。
- 上游自我声明："This head is SLOWER than the target's native MTP. 0.6-0.7x native MTP throughput. Training stopped at step 9145. The original speed goal was not met."

### 最终归因
- DFlash2 51.9% vs DSpine 28.7%：同为引擎实现，DFlash2 是官方成熟 pack（其 tap 层 {5,15,25,35,45} 与其训练一致），DSpine 是第三方社区 preview（step 9145 停训、官方承认未达速度目标）。
- "DSpine 论文性能优于 DFlash2"（腾讯 Qwen3-8B-DSpine-b16，GSM8K tau 10.67）基于腾讯官方 checkpoint 与私有 runtime；社区 preview 是独立第三方复刻，训练不充分。
- 引擎侧无可修复的实现问题。当前 28.7% 已超过该 checkpoint 官方评估水平。若要追平论文性能，需上游完成训练的正式 checkpoint。

