# DSpine on Strata — 移植设计（feat/dspine）

靶权重：`ProCreations/Qwen3.8-Flash-Next-DSpine-preview`（已下载至 13.87:/data/Strata-data/dspine/src/，SHA-256 678d314c… 校验通过）。
参考实现：`raw/dspine-llamacpp.patch`（数学唯一权威）。宿主：Strata `Dflash2Drafter`（engine/src/core/dflash2.cpp + kernels/cuda/dflash2.cu）。

## 1. 靶权重结构（78 张量，实测 safetensors 头）

- 骨架：6 层 dense，hidden 2560、FFN 10240、32Q/8KV/128、rope_theta 1e7、eps 1e-6、taps [1,12,23,34,45]（fc.weight [2560,12800]）、context_window 4096、无 conv 张量、mask_embedding [2560]（无 mask token）。
- bridge（取代 candidate_selector）：code_size 1024、message_size(rank) 512、codebook BF16 [248320,1024]、early_read_weights [5,1024,2560] + read_weight [1024,2560]（层 5 用后者）、feature_write_weights [6,2560,512]、gate [512,1024]+bias [512]、predecessor_gate/prev [512,1024]。
- proposal_policy.json：token_ids 189090 项（即 draft vocab，int32 直写 .bin 与 --mtp-draft-vocab 同格式）。
- block_size 16（引擎 kRows=8，用 8 行块：anchor+7，实测前缀接受 6/8，够用）。

## 2. Pack（tools/dspine_pack.py，DF2P v1 复用）

- cfg：hidden/layers=6/heads/kv_heads/head_dim/inter=10240/window=2048/rope_theta=1e7/eps/mask_token=0/vocab=248320/taps=1,12,23,34,45 + 新增 `code 1024`、`msg 512`、`dspine 1`、`cand 16`。conv_group/rank 不再写（引擎按 dspine 键分支）。
- 张量：骨架同 dflash2_pack（矩阵 q8_0，`--q4_0` 可选；norm f32）；bridge：codebook 保持 bf16 原样（`dspine_codebook`，名字含 `_codebook`，f32 计算时核内转）；read.0-5 / write.0-5 / gate / gate_bias / pred_gate / prev 全 f32（对齐补丁"bridge 保持高精度、仅 codebook 可量化"的规则）；`mask_embedding` f32。
- read 拆分：early_read_weights[i] → `dspine_read.<i>`（i=0..4），read_weight → `dspine_read.5`。

## 3. 引擎（Dflash2Drafter 增加 dspine 模式）

### 3.1 加载（dflash2.cpp）
- `load()`：cfg 新增 `dspine` 键 → `dspine_ = true`。dspine 时校验放宽：`L_<=8 && rank_==512(来自 msg 键) && N_==2560`，不校验 rank_==256/conv。
- 张量上传不变（bf16/f32 直接 memcpy，q8_0/q4_0 tile）。
- `alloc()`：dspine 分支 — dyn_ 不分配（640×8 无所谓，保留无害）；新增 `codes_ [L_*B*1024]`、`gatep_ [L_*B*512]`(q)、`predp_ [L_*B*512]`(s)、`prevp_ [L_*B*512]`(v)、`msg_ [B*512]`、`delta_ [L_*B*2560]`（可复用 gate_ 空间则复用）、`rms_ [B]`、`stash_raw_/stash_q`（末层 raw=cur 写前、q=gate·codes 无 bias）、`lattice_ [7][2560]`（16 cand float + 256 分数 + pad）。
- `embed_` 语义替换：dspine 时 block 行 0=anchor embedding、行 1..7=pack 的 mask_embedding（引擎核 `df2_fill_mask`，bind 后 f32 常驻 blob，免词表 mask_token）。

### 3.2 每层 bridge write（record_block，替代 conv 链）
数学（补丁 build_dspine_write，B=8 行）：
1. `rms[t] = sqrt(mean(cur_t²))`（标量/行）
2. `codes[t] = L2norm(rms_norm(cur_t, eps)) @ read_l^T`，再 `*= sqrt(1024)` → codes [B,1024]
3. 行 0（anchor）的 code 用 `codebook[anchor_token] * sqrt(1024)` 替换
4. `q=B→gate·codes`、`s=pred_gate·codes`、`v=prev·codes`（各 [B,512]）
5. `msg[t] = sigmoid(q[t] + s[t-1] + gate_bias) * v[t-1]`（t=1..7；t=0 无消息）
6. `delta = write_l·msg`，`cur[t] += delta * rms[t]`
- 末层（l=5）stash：raw=cur(加 delta 前)、rms、q（供 lattice）。
- 实现为 3 个融合核 + 现有 df2_gemm 不适用（权重是 f32）→ 新核 `df2_dspine_read`（GEMM f32 权重 + rms_norm + L2 + scale，B 列）、`df2_dspine_msg`（gather anchor code + 三个投影 GEMM + gate 组合）、`df2_dspine_write`（write GEMM + rms scale + residual + stash）。n_cols≤8 的小矩阵乘用简单 warp-per-row f32 GEMM 即可（Orin fp32 ~280 GFLOPS，bridge 全层约 190 MFLOP ≈ <1ms）。
- 无 conv：`df2_conv*` 调用在 dspine 分支全部跳过；`rms_quant` 系列保留（层间量化路径不变，权重仍是 q8_0/q4_0 → df2_gemm 原样）。

### 3.3 末层精修格（替代 df2_select 的 selector 打分）
数学（补丁 build_dspine_lattice）：对行 t=1..7、候选 j=16：
- 前驱 code：t=1 用 anchor 的 codebook 行；t>1 用行 t-1 的第 j 候选 token 的 codebook 行（×sqrt(1024)）
- `gate=sigmoid(pred_gate·c_pred + q_t + b)`；`msg=gate*(prev·c_pred)`；`delta=write_5·msg`；`refined=(raw_t + delta*rms_t)` 过 `norm.weight` rms_norm
- `table[k][j] = dot(refined_j, head_row(cand_k))`（cand 的 head logits 另算：refined 行对 16 个候选 head 行做点积）
- 打包行 `[16 个候选 token(f32) | 16×16 分数(前驱为主序) | pad→2560]`
- 新核 `df2_dspine_lattice`（112 个小 GEMM 序列 + norm + 打分）+ `df2_dspine_walk`（左到右：j* = 上一选在当行候选表的下标；k* = argmax table[k][j*]；prob = 该行候选在 j* 列上的 softmax）。输出仍走 out_tok_/out_prob_，引擎上层零改动。
- head top-16 复用 `df2_topk`（kDf2TopK=16 == candidate_count）。

### 3.4 generate.cpp 接线
- `--draft dspine`：与 dflash2 同路径（dspine_ 标志在 pack 里，引擎类同一个）。最小改动：`o.draft=="dspine"` 视同 dflash2（选项校验、加载、cap、日志 `DSpine drafter on`）。控制层 drafting 模式加 `dspine`。
- 不改 Metal/SYCL（CUDA/HIP 由同一 .cu 覆盖）。

## 4. 控制层（terminal/strata_control/）
- `drafting.py`：`MODES += ("dspine",)`；DSpine pin（safetensors sha + proposal_policy sha + config sha）、`DRAFTER_MIB["dspine"]`。
- `drafting_fetch.py`：mode dspine → 下载校验 + 调 `tools/dspine_pack.py` 产出 `<data>/dspine/*.pack` + token_ids → `draft_vocab.bin`。
- serve run config：`"drafting": "dspine"`。

## 5. 已知偏差（记录，不影响验收）
- 引擎 ring 2064 行、window 2048：靶 config context_window 4096 → 长对话草稿质量或轻度下降（verify 兜底，只影响 tau）。
- block 8 行 vs 靶 16：实测前缀 6/8，损失有限。
- preview 权重自述慢于原生 MTP（tau 1.80-1.87）：迁移验收标准 = 功能正确（greedy 一致、接受率与官方 tau 同量级），不是提速。

## 6. 验证路径（不中断 8000 服务）
1. worktree 单独 build 引擎（`terminal/build-dspine/`）+ dflash2_parity 风格冒烟：`dflash2_parity dspine.pack case.bin`（合成 taps，验 load+draft 全链路核可跑通、fn 行与 numpy torch-port 余弦一致）。
2. `--serve --port 8123` 轻量实例（模型不可双载 → 用 --help/加载失败信息只验 pack 加载路径 + 引擎日志 `DSpine drafter on`；完整 E2E 留到合并重启窗口）。
3. 合并：`git diff main..feat/dspine > dspine.patch` → 主树 apply → 受控重启（分钟级，属预期变更）→ greedy_probe 一致性 + /metrics drafting + 接受率采样。
