# DSpine（feat/dspine 分支）部署指南

> 归档版本：2026-12-04 · 引擎 0.1.72 · 目标平台 Jetson Orin（CC 8.7, UMA 62GB）· commit 03bb4f48

## 1. 组件清单

| 组件 | 来源 | 说明 |
|---|---|---|
| 引擎源码 | `dspine-feat-src.tar.gz`（git archive feat/dspine） | worktree /data/strata-wt/dspine 全量快照，含 engine/terminal/tools |
| 迁移补丁 | `patches/dspine-migration.patch`（3331 行，6 M + 2 新文件）/ `patches/dspine-full.patch` | 打入主树 /data/Strata |
| drafter pack | `<data>/dspine/qwen3.8-flash-next-dspine.strata1-q8.pack`（1.31GB, sha 7cdf0498…） | DF2P v1 格式，dspine_pack.py 从 HF repo 转换 |
| draft vocab | `<data>/dspine/dspine_draft_vocab.bin`（756360B, sha 38b1fe39…） | 189090 int32 升序 proposal token ids |
| 上游 checkpoint | `ProCreations/Qwen3.8-Flash-Next-DSpine-preview` @39783aab | 经 `strata drafting plan/fetch --mode dspine`（drafting_fetch.py）下载校验 |

## 2. 构建与部署流程

```bash
# 1) 打源码快照（本归档已含）
cd /data/strata-wt/dspine
git archive --format=tar.gz --prefix='dspine-src/feat-dspine/' feat/dspine -o /tmp/dspine-feat-src.tar.gz

# 2) 编译（禁并发编译与密集停启，Jetson nvgpu 死锁教训）
cd /data/strata-wt/dspine/terminal/build-dspine && cmake --build . -j 12   # 仅单实例，勿与引擎重启并发

# 3) 冒烟（32-token greedy 与无 drafter 基线逐 token 一致）
strata --pack <target-pack> --native <native.gguf> ... --spec 6 \
  --draft dspine --draft-model <dspine.pack> --mtp-draft-vocab <draft_vocab.bin> \
  --draft-fallback none --tokens-file <p> --max-new 32 --greedy

# 4) 换正式服务二进制 + 切配置（tools: work/cutover_dspine.sh, work/verify_dspine_8000.sh）
sudo systemctl stop strata.service
sudo cp /data/strata-wt/dspine/terminal/build-dspine/strata /data/Strata/terminal/engine/strata
sudo sed -i 's/"drafting": "dflash2"/"drafting": "dspine"/' /data/Strata/terminal/strata-unsloth-ud-iq4_xs-v31.json
sudo systemctl start strata.service
```

## 3. 验证清单（全部 PASS 判据）

1. `/v1/models` → `"value": "loaded"`
2. `/metrics` → `"drafting": "dspine"`（JSON 字段；grep 用该形式，勿用 drafting=）
3. 引擎日志 → `DSpine drafter on (<pack>, graphs captured in ...)`
4. chat 实测正常出词

## 4. 运行开关（诊断/回退）

| env | 作用 |
|---|---|
| `STRATA_DSPINE_DUMP=<dir>`（+`STRATA_DF2_PROFILE=1`） | 逐环数值 dump 诊断（2 轮，默认关） |
| `STRATA_DENSE_I8_TC=0/1` | 禁/启用 INT8 TC mmvq 路径（head 默认走 dense_i8_tc，CC>=75） |
| `STRATA_DF2_HEAD_IL=0` | head 改走标准 native_mmvq（默认 il 路径，三条路径输出 bitwise 一致） |
| `STRATA_NO_MMVQ_ROWS2=1` | mmvq multi kernel rows=1 变体 |
| `--draft-fallback none` | 不加载 MTP fallback 层 |

## 5. 回滚

- 二进制备份：`/data/Strata/terminal/engine/strata.predspine`
- config 备份：`strata-unsloth-ud-iq4_xs-v31.predspine.json`
- 回滚 = 恢复旧二进制 + config drafting 行改回 dflash2 + 受控重启。

## 6. 性能事实（2026-12-04 基准）

- 8000 A/B（4 prompt × 2 轮 × 256 tok，T0）：DSpine 13.28 tok/s / 28.7% 提案接受 vs DFlash2 19.20 tok/s / 51.9%。
- 引擎实现全链路数值证明正确（head/lattice/bridge parity 全绿）；差距来自社区 preview checkpoint（官方自认未达速：0.6-0.7x native MTP，step 9145 停训）。
- 本集成 28.7% / tau≈2.43 已优于该 checkpoint 官方 CPU FP32 评估（≈17% / tau 1.85）1.7 倍。
- 若当前负载追求速度，可切回 dflash2；DSpine 正式性能需上游完成训练的 checkpoint。

## 7. 已知事故教训（勿重蹈）

- Jetson Orin：并发 CUDA 编译（-j12）+ 反复停启引擎 → nvgpu GPU channel 死锁（D 状态），唯一恢复 = 重启主机。
- 诊断 dump 必须在目标流上 cudaMemcpyAsync + StreamSynchronize（null-stream 与 non-blocking 流竞态读陈旧数据）。
- 比对剪枝词表（dvocab）权重必须逐行 gather，禁止连续 frombuffer 假设（dvocab 升序≠连续，gap 31276 个）。
