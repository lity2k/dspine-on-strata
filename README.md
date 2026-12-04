# dspine-on-strata
腾讯优图 DSpine（DFlash 改进型并行草稿器）迁移到 Strata 引擎 0.1.72 的实现与验证。
* 所有代码完全由workbuddy+qwen3.8-flash-next、hy4-flash、glm5.3-flash生成。无法确保正确，亦未投入生产。
引用模型：https://huggingface.co/ProCreations/Qwen3.8-Flash-Next-DSpine-preview

## 内容

| 文件 | 说明 |
|---|---|
| `0001-DSpine-parallel-tree-drafter.patch` | DSpine 全部实现（`git format-patch`，单 commit：12 文件 +4439/-1446）。基于上游 Strata 0.2.24（0.1.72 引擎）。应用方式：在匹配基线 repo 上 `git am 0001-*.patch` |
| `DEPLOY.md` | 部署指南：构建/部署流程、验证清单、诊断 env 开关、回滚 |
| `DESIGN-dspine-on-strata.md` | 设计文档：数学约定、lattice/bridge 契约、迁移方案 |
| `bench-dspine-vs-dflash2.md` | 基准对比 + 根因排查记录（引擎实现零 bug 的完整证据链） |
| `STATUS.md` | 任务状态记录 |

## 关键结论（2026-12-04）

- 引擎 DSpine 前向数值全链路验证正确：bridge 逐层 / lattice / head mmvq 与 numpy fp32 复算 cos=1.000000。
- 生产 bench 提案级接受率 28.7%（tau≈2.43），优于上游 checkpoint 官方评估折算（≈17%）。
- 接受率低于 DFlash2（51.9%）源于社区 preview checkpoint 训练不充分（step 9145 停训），非实现问题。
