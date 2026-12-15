# 动态双洞 E16/E17：共同候选曲面和回溯拓扑诊断

仓库根目录，双洞引擎环境：

```sh
OPENBLAS_NUM_THREADS=1 python -m experiments.binary_black_hole.horizons.dynamic --output output/bbh-dynamic
```

用 `--quick` 可只回溯每模型 64 条、输出步距约 (1M)；共同面扫描不变。完整模式比较 256/512 角向种子、0.5/0.25 时间间距和 0.99/1/1.01 椭球初值大小。默认回溯到 (875M)，可用 `--stop` 调整。固定仓库样本和单位 (M=1)（初始总质量），比较冻结 ADM-SKS ([-8,+3]M) 和仅提前起点的 ([-12,+3]M) 五次窗口，偏移相对同一 (t_c)。输出独立目录内的 report.json 及 NPZ，均不覆盖旧数据。小型归档见 [dynamic_summary.json](dynamic_summary.json)，可用全量命令生成详细求解记录。

## E16：共同候选曲面

中心固定在原点，以 (L=4,8,12) 球谐函数拟合零外膨胀曲面。使用前一成功切片的高阶解作为热启动，从晚期恒定 Kerr 向前扫描；失败后退回静态种子。数值筛选要求 L12 在独立角网格校验和将度规差分半宽减至 (5\times10^{-5}M) 后均满足 (max|M\Theta_+|<10^{-5})。这只筛选数值根，不是时空模型精度阈值。未验证最外性、MOTS 稳定谱、多个可能分支或非星形曲面；首次找到根的切片不是共同视界的形成时间。

report.json 中 `surfaces` 的 `status=low_residual_candidate` 才提供 `center,L,coefficients`，`validation` 是细步长复测，`order_scan` 包含各角阶内部和独立残差、几何面积及截线固有长。无法求解仍保留失败原因，不把无法找到的切片解释为不存在共同面。`signed_level` 仅返回数值曲面的内外符号，不能代替对光线终点的独立判定。

## E17：生成元诊断与掩膜

从 (t_c+5M) 的单 Kerr 椭球以未来向外法协动量为种子，沿 E08 Hamiltonian 以 DOP853 向过去回溯。坐标时积分保留 (h=10^{-4}M) 空间中心差分。Fibonacci 角向取样由凸包构造初始外向定向三角网格。监测两个数值代理：

- 位 1：光束聚焦/翻折候选。三角面在坐标 Euclidean 空间的面积向量投影到平均协动量方向；投影低于同一初始面的 5%（包括翻转）时标记三个顶点。不是协变的光束焦散条件。
- 位 2：非邻接生成元穿越候选。排除初始网格共边点对，对输出间距内的线性轨迹，以同一坐标时的最小距离筛选接近点对；阈值为初始边长中位数的 12%。不是精确世界面碰撞，可能漏掉三角面内部交叉、时间区间内的反复折叠，也可把近而未交的点标记为候选。

掩膜沿向过去时累积。这是保守的几何隔离，不是删除已证明离开事件视界的生成元。组件是**原网格在未标记顶点上的诱导图**，大小可受阈值和取样影响。NPZ 包含 `t,position,flags,faces,direction`，所有图层都是坐标数据。若批积分无法推进，报告 `unresolved_integration`，只保留有效前缀，不能假定剩余点被捕获。无论是否跨越合并窗，`topology_status` 和 `capture_validated` 保持 `unresolved`、`false`。该流程尚未重建连通分支的全局因果边界，也未验证相机光线捕获；成像阶段可用掩膜定位误差，而不能将其涂黑。

```sh
OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests/engines/binary_black_hole
```
