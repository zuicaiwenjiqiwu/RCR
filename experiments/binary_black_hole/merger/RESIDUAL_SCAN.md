# E19 第二轮：用相同坐标比较合并窗

沿用[第一轮冻结协议](README.md)、原始 SKS 和 ADM-SKS V1，不修改默认引擎。此处只检查候选度规的约束与四维曲率，不用残差替代视界、光学或独立 NR 基准。窗口相对 $t_c=898.711912089024M$；`early` 指 $[-12,3]M$ 五次窗，`wide` 指另加的 $[-16,3]M$ 五次窗。两个名称不要混用。其余组沿用首轮：`late`、`septic`、`bump`、`staggered`、`staggered-kinematic`。早晚窗只改变切换时间，分组参数见 JSON。

## 复现与读数

在仓库根目录执行，输出目录须不存在：

~~~sh
python -m rcr test binary_black_hole
python -m experiments.binary_black_hole.merger.residual_scan output/e19-round2 --raw
python -m experiments.binary_black_hole.merger.residual_scan output/e19-refinement --n 24 --times 890 893 895 896 898 900 910
~~~

采样是固定的笛卡尔单元中心，无随机数。bulk 为 $[-3,3]^3$，core 为 $[-1.5,1.5]^3$；没有移走几何中心，也不跟随各组黑洞位置。12 档分别是 1728 点、最近正高度 0.25M 和 0.125M；24 档分别是 13824 点、最近正高度 0.125M 和 0.0625M。core 是几何中心对照，不叫作视界外、穿越喉部或因果域。两立方盒独立汇总，不把重叠区重复加权。默认 25 个时刻含 875M、888–903M 每整数坐标时、910M、所有窗口起止及 $t_c$。

沿用[残差诊断](../residuals/README.md)的坐标时、切片法向标架与 33 点二阶中心差分，三档半宽 $0.02,0.01,0.005M$，与采样间距独立。比较四列：$(\mathcal H, \lVert\mathcal M\rVert, |R|,\epsilon_R)$，单位 $M^{-2}$（若写上 $M^2$ 则无量纲）。$\epsilon_R$ 是局域 Ricci 张量欧氏范数，非洛伦兹不变量；比较使用各模型自身的切片法向。$\mathcal H$ 在原始数组中带符号，分位统计一律取绝对值。此处统计等坐标权重。对收敛，先在每一点算相邻半宽的局域 Ricci 矩阵差范数，再取 P95；两段 P95 的比值可检验采样上的二阶趋势，但不能用来否定尖峰附近的较差收敛，尤其在过渡端点或近坐标盘处。

- `native` 用该模型最细半宽合法的点。计数刻画覆盖而不是正确率。不同模型覆盖不同，不能把该统计当成交集上的逐点改善。
- `common` 用全部模型及三档都合法的点；原 SKS 缺口会缩小共同域，故可以漏掉 ADM 合法但残差大的核心。
- `pair_vs_v1 / v1_on_pair` 用候选和 V1 三档的成对交集，避免由 SKS 的缺口主导。两种掩码都不代表物理有效域。
- `residual-scan.json` 含精确参数、数据摘要及各模型全部统计；`comparison.csv` 为可直接筛选的截面表；`--raw` 另保存每时刻、每盒子的 NPZ，含 `points[N,3]`、`labels[K]`、`values[K,3,N,4]`、`flags[K,3,N]`、`step_tensor_delta[K,2,N]`、`common[N]`。掩码 1/2/4/8 含义见[输入诊断](../residuals/README.md)，16 表示该模型在此差分档整体未能构造度规。非法值为 NaN，不填零。可以与第二轮验收通过的两模型候选视界求外部交集再分析。
