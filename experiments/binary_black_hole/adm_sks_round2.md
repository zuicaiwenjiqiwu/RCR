# ADM-SKS 第二轮：曲率、共同候选面与光学

以第一轮 `a157261` 为基准。第二轮比较的是半解析近似，不是爱因斯坦场方程的完整演化，也不替换默认探针、轨道或生产配置。

## 同一坐标事件的对照

| 名称 | 度规 | 合并窗相对 $t_c$ |
|---|---|---|
| 原始对照 | SKS | $[-8,3]M$ |
| 冻结基准 | ADM-SKS V1 | $[-8,3]M$ |
| 加宽窗 | ADM-SKS | $[-12,3]M$，四通道均用五次权重、独立 boost |

使用同一 Einstein Toolkit 衍生样本和 $G=c=M=1$ 约定。$t_c=898.711912089024M$ 是原始数据的一个时间锚点，不是候选模型共同视界的形成时刻。比较时间 895、898、900M。光学观测发生在相机事件，光线跨越多个早期时刻；不能把相机时刻的二维残差切片当作整条光线的误差。

在合并窗口内，先看共同有效域，再看 ADM 自身有效域和强场尾部，不把 SKS 失效导致的取样缺口算成 ADM 的改善。E16 与 E19 可按相同轨道、时间、过渡参数做空间配对；选择两个数值候选面以外、且两度规所有差分档位均有效的同坐标点。在两个星形曲面的径向 level 值上另设 0.05M 的坐标余量，不把它当成固有距离或经过证明的因果边界。标架残差是各自度规的切片法向观察者测量，不是同一物理四速度上的张量差。

E17 的网格标记与 E21 光线分类分开处理：表观视界候选面、潜在焦散/交叉、坐标盘、时间窗结束都不能直接变成捕获像素。「到背景」只表示到达有限半径天球，不是到达零无穷远。下阶段制作前仍需验证共同事件视界拓扑、不同视角及数值/物理不确定度。

## 复现

所有命令从仓库根目录执行，CPU FP64，无 GPU、无视频。用新输出目录避免覆盖数据；完整实验的逐点数组与网格不进 Git。

~~~sh
python -m pip install -r engines/binary_black_hole/requirements.txt
python -m pip install matplotlib
python -m rcr test binary_black_hole
python -m experiments.binary_black_hole.merger.residual_scan output/e19-round2 --raw
python -m experiments.binary_black_hole.horizons.dynamic --output output/e16-e17-round2
python -m experiments.binary_black_hole.integration.exterior output/e19-round2/residual-scan.json output/e16-e17-round2/report.json output/e16-e19-paired.json
python -m experiments.binary_black_hole.integration.plot output/e19-round2/residual-scan.json output/e16-e17-round2/report.json output/e16-e19-paired.png
python -m experiments.binary_black_hole.round2_optics.run output/e18-e21-round2
~~~

[窗口扫描](merger/RESIDUAL_SCAN.md) · [共同面与生成元](horizons/dynamic.md) · [光束与二维图](round2_optics/README.md) · [配对统计](integration/paired_exterior.json) · [同切片叠图](integration/paired_exterior.png)

## 数值验收与判断

**保留 ADM-SKS V1 作诊断基准。** 加宽窗在若干合并切片降低残差，也会改变候选面和可到达背景的光线；没有证据把它升为生产默认。保留原 SKS 作为对照。以下不是对完整数值相对论的外部精度验收。

- **曲率（E19）：** 890M 核心网格，全模型共同有效点的局域 Ricci 范数 P99，V1→加宽为 9.119→6.009；若把 ADM 自身所有有效点纳入，P99 反而从 33.552 升到 49.974。近区尾部与采样掩码同等重要，不只看共同域的较低统计量。另一个配对检验中，898M 的 1,520 个候选面共同外侧采样点，Ricci 范数 P95 为 0.0430→0.0224。这只对所采样的几何区域成立。
- **共同面与生成元（E16–E17）：** 895/898/900M 两窗都通过数值膨胀率筛选，893M 仅加宽窗通过。后者不能用来判定共同视界形成时刻。12 组回溯都到 875M；改变生成元网格后，剩余连通分量不支持稳定的双分支判定。候选面最外性与全局捕获均未证明。
- **光束（E18）：** Minkowski 的 Jacobi 矩阵回到 $D=\lambda I$；单 Kerr 真空控制的投影 Ricci 峰值约 $6.1\times10^{-10}$。同一代表性 ADM 光束上，Ricci 聚焦项约 $1.87\times10^{-3}$，Weyl 光学潮汐约 $6.14\times10^{-3}$。这里比较的是沿这条光束的分量峰值，不能推为全画面的比例。
- **诊断光学图（E21）：** 898M、64²、28M 回溯预算的冻结 V1 下，1,394 条到有限背景球，2,702 条未判定；步长减半未改变这些分类。32² 的冻结/加宽窗同像素对照有 19 条分类不同，346 条共同到背景；背景交点坐标分量 RMS 差为 $0.145M$。同帧的 64 像素中心采样线，回溯从 28M 延到 52M 后，两种窗口的背景交点数都由 4 增到 25。没有把预算截止、内区数值异常或候选面当作黑洞捕获。

下一步若要做诊断渲染，建议优先延长代表像素的追踪时间，并对生成元网格及掩码进一步做收敛验证。只对已完成分类的区域做成像展示，保留不确定图层。
