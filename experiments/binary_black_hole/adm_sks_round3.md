# ADM-SKS V1.2 第三轮：区分预算、数值诊断与时空模型

基准是第二轮 `5cfc262`。各实验接到诊断入口；原 ADM-SKS V1、默认轨道和默认渲染均不改动。本轮不做正式影片，不把半解析模型当作完整数值相对论。

| 实验 | 本轮要解决的问题 | 不可据此推出 |
|---|---|---|
| E24 | 相同光线延长时间后，未知终点有多少变为有限天球交点；剩余有多少触发数值保护 | 未到背景或状态发散等于捕获 |
| E25 | 不同种子是否给出不同 MOTS，数值稳定性和等效零能量条件是否支持解释面积下降 | 稳定候选面必然是最外面或事件视界 |
| E26 | 连续焦散/穿越诊断、分辨率和独立水平集控制能否厘清拓扑歧义 | 掩码的连通分量就是物理拓扑 |
| E27 | 分通道修正能否同时改善近区曲率、候选几何及经光线采样的量 | 单个度规残差或单光束更小便可替换默认 |
| E28 | 代表方向沿可追溯光路的 Ricci/Weyl 积分、Jacobi 响应和数值掩码 | 该比率是严格成像误差上界或未采像素也可靠 |

## 统一约定

采用同一 Einstein Toolkit 衍生样本和 $G=c=M=1$。统一比较冻结 ADM-SKS V1 的 11M 窗、15M 同步过渡窗及已有分通道试验配置；比较的坐标时不等于物理固有时。固定相机发射事件与屏幕像素，不把两模型沿不同轨迹的潮汐差异当作同一事件上的局部张量差异。时间预算和有限球背景的结论都依赖选定相机、终止条件和模型参数。

### 分通道轨道一致性检查

```sh
python -m experiments.binary_black_hole.round3_integration.kinematics output/round3-kinematics.json
```

[结果](round3_integration/kinematics.json) 使用 $t-t_c\in[-17,4]M$ 的 2,001 个时间点。V1 和 15M 同步窗指定的瞬时 boost 与中心收缩轨迹的坐标导数最大相差约 0.140c 和 0.125c；启用中心导数规则的分通道候选在定义上两者一致。四组的抽样 boost 都亚光速；这不保证非采样点、场方程、因果隔离或光学优越性。

### 同方向、同终点分类的光学对照

将 E24 输出交给交叉检验。先逐像素检查延长预算不会改写已终止光线；提高诊断保护阈值亦不得撤回已有天球交点。比较只使用三种度规及 V1 半步长复算均到达有限天球的同方向集合。

```sh
python -m experiments.binary_black_hole.round3_integration.ray_comparison output/round3-optics output/round3-shared-rays.json
```

[汇总](round3_integration/ray_comparison.json)：相机事件 898M，32×32 网格，160M 回溯上限及 $\max|p_\mu|=10^4$ 数值保护，四组共同到球 726 条。在同一掩码下，相对 V1 的天球交点坐标分量 RMS：V1 积分步长减半 $2.01\times 10^{-4}M$、15M 窗 $0.659M$、分通道运动学候选 $1.483M$。它们是模型敏感性，不是与真实时空的误差。发生变化的光学结构不能用 RK4 半步长差来解释，也不能以单个残差指标裁定哪一组更接近真实解。

### 复现入口

```sh
python -m pip install -r engines/binary_black_hole/requirements.txt
python -m pip install matplotlib
python -m rcr test binary_black_hole
python -m experiments.binary_black_hole.round3_optics.run output/round3-optics
python -m experiments.binary_black_hole.horizons.e26 --output output/e26.json
python -m experiments.binary_black_hole.horizons.mots_branches output/e25-e27
```

详见 [E24/E28 光学诊断](round3_optics/README.md)、[E25/E27 稳定性和分通道扫描](horizons/MOTS_STABILITY.md)、[E26 连续交叉和水平集](horizons/e26.md)。上述长时长/高分辨率试算均为诊断，不产出正式影片。E26 的大网格短时间带不能替代跨 875M 的分辨率收敛；任何被候选上限截断的区间也不能拿来证明没有交叉。

## 实测结论

**保留 V1 作为基准。** 第三轮把「预算不足」「终点因数值保护而未知」「候选几何及光学对近似度规的敏感性」分开了，但没有验证全局捕获边界。

- **E24：** 898M、32×32 冻结窗诊断，有限背景交点数随回溯预算 28/52/80/120/160M 为 348/724/733/733/733。到 80M 时其余 291 条轨迹因坐标动量保护停下，而不是被判为捕获。保护从 $10$ 提至 $10^4$ 会把停机时间后移，但不增加本组最终到背景的条数。步长减半也不改变最终的分类。见[时间预算图](round3_optics/results/budgets.png)。
- **E25：** V1 的共同候选面在 895M 至 900M 由 $51.041M^2$ 降至 $39.238M^2$。898M 附近分别用 0.2M、0.1M 两档时间差续接同一根，面积导数约 $-2.43M$，管法向平方在所有抽样角度为正，即拟合的候选管局部类时。局域 MOTS 稳定算子筛出的主特征值约为 $0.2554M^{-2}$，约 78.6% 的候选面面积在两档差分裕量筛选后仍有负等效出射零应力。这是近似几何的诊断，不是实际物质测量，也不能单凭它断言面积变化的唯一原因。被求解的不是已验证的事件视界，此结果不能用来声称违反面积定理。四种模型共 32 个切片组合中找到 27 个通过有限半径筛查的可局域稳定候选，另外 5 个未解析；任何一片未找到第二个通过筛查的根，不等于证明最外性。见[局部连续管数据](horizons/results/e25-tube.json)和[稳定性图](horizons/results/e25-stability.png)。
- **E26：** 512、2048 和局部加密网格找到了候选接触，角采样变化引起的候选时间差大于半步长带来的变化。冻结窗 8192 条生成元回溯至 883M 的 42 个区间中，20 个超过候选配对上限，不能排除没有被检查的接触。独立水平集在单 Kerr 上随网格收敛，但在动态合并区偏差仍明显。没有确认双分支拓扑。见[测量和限制](horizons/e26.md)。
- **E27：** 分通道运动学候选在 898M 核心样本的 Ricci 范数 P99 由 V1 的 26.43 降到约 4.70；在 895M 各自有效核心样本则由 48.65 升到约 63.11。候选面的局部面积下降在 898M 变慢，但在 895M 加快。光路终点也对窗口改变敏感，不根据任一项单独择优。见[扫描结果](horizons/results/e27-curvature.json)。
- **E28：** 三种过渡均完成相同 8 条方向的全程光束积分，独立 DOP853 与 RK4 的有限球交点差最大 $6.70\times10^{-5}M$。相机加权平均平方 Ricci 积分为 V1 $2.20\times10^{-5}$、15M 窗 $1.58\times10^{-5}$、分通道运动学候选 $4.12\times10^{-5}$。15M 窗在这个抽样集合较低，但相邻未采像素不能据此插值为可信。光线的 $\eta_{\mathrm{optical}}$ 是按仿射参数积分的范数之比，与平方积分的诊断量分开。平直控制中分母为零，两个比率都不输出有效数值。[仅保留已测像素的稀疏图层](round3_integration/optical_sparse_map.npz) 中，未采和无定义位置用 NaN，不填成零。

稀疏图层可用以下命令从 E24/E28 同一输出目录生成；里面还保留所有像素的终止原因和到达有限球的频移诊断：

```sh
python -m experiments.binary_black_hole.round3_integration.sparse_maps output/round3-optics output/optical-sparse-map.npz
```
