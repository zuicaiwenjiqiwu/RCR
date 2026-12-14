# RCR V2.0 · Phase 0 研究索引

首个应用：可穿越虫洞第一人称短片。这里记录依据和迁移决策，不包含新渲染器，不替代 Phase 1 审计。45 秒 Kerr 短片作为独立稳定基线保留。

| 文件 | 用途 |
|---|---|
| [LITERATURE_REVIEW](LITERATURE_REVIEW.md) | 文献地图、优先级、阶段验收状态 |
| [PAPER_READING_NOTES](PAPER_READING_NOTES.md) | 原文定位、模型假设及不可直接照搬的内容 |
| [EQUATION_REGISTRY](EQUATION_REGISTRY.md) | 数学和接口约定、解析参考值 |
| [OPEN_SOURCE_REVIEW](OPEN_SOURCE_REVIEW.md) | 固定源码版本、真实调用链、迁移建议 |
| [ALGORITHM_COMPARISON](ALGORITHM_COMPARISON.md) | 候选算法、验收指标及降级路径 |
| [LICENSE_REGISTER](LICENSE_REGISTER.md) | 使用边界、许可证与第三方资产规则 |
| [REFERENCE_IMPLEMENTATION_PLAN](REFERENCE_IMPLEMENTATION_PLAN.md) | Codex 下一阶段可执行计划，测试先行 |

## Git 约定

跟踪本目录的原创 Markdown、公式约定和参考数据生成说明，方便代码评审时回溯算法与来源。论文 PDF、上游仓库副本、完整星表、EXR/视频、生成缓存不提交。建议统放现已忽略的 `runtime/research/` 和 `output/`；如果确需本地并置，只按子目录忽略，例如 `/docs/research/_downloads/`、`/docs/research/_upstream/`。不全局忽略 PDF，不提交上游源码或第三方资产来代替引用。
