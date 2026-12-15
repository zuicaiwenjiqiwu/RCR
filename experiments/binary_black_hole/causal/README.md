# 动态时空因果结构实验

2026-12-15 · CPU FP64 · Windows，Python 3.13.5，NumPy 2.2.6，SciPy 1.16.2。无随机抽样，作者代码对照的独立种子见[复现记录](../author_reference/README.md)。[物理结果与验收](../../../docs/research/binary_black_hole/causal_results.md)。

## 复现方法

在仓库根目录安装[引擎依赖](../../../engines/binary_black_hole/requirements.txt)。仅 profile 作图另需 matplotlib（实测 3.10.6）。命令使用全新目录，重跑请成组改名。实验读取同一份[轨道样本](../../../engines/binary_black_hole/examples/gw150914.npz)，每次 compare 记录其 SHA-256。所有计算采用 $G=c=M=1$，笛卡尔坐标，$(-+++)$，时刻为数值模拟坐标时。原始 probe 保持不变。

~~~sh
python -m rcr test binary_black_hole
python -m experiments.binary_black_hole.causal.compare output/fields scan constraints sensitivity continuity
python -m experiments.binary_black_hole.causal.profile output/profile
python -m experiments.binary_black_hole.horizons.run --output output/surfaces
python -m experiments.binary_black_hole.causal.compare output/optics limits rays
python -m experiments.binary_black_hole.causal.lens_check output/optics
python -m experiments.binary_black_hole.causal.midpoint output/optics/midpoint.json
python -m experiments.binary_black_hole.causal.adaptive output/optics/adaptive.json
python -m experiments.binary_black_hole.causal.area output/optics/radial_area.json
~~~

另外两项需按[作者代码](../author_reference/README.md)构建受信的参考库、按[归档说明](../data_audit/README.md)取得原始 tar.xz。c_control 的第一个参数指向本机构建的库所在目录。

~~~sh
python -m experiments.binary_black_hole.causal.c_control output/bbh-reference/recheck output/fields/c_control.json
python -m experiments.binary_black_hole.causal.compare output/nr nr --archive output/bbh-g0/GW150914_28.tar.xz
~~~

## 三组模型

[Candidate](../../../engines/binary_black_hole/physics/candidates.py) 提供 raw（允许检查无效号差）、metric（检查有限性与号差）和 q 方法。轨迹、质量、相机、合并窗口及自旋约定见[引擎说明](../../../engines/binary_black_hole/README.md)。默认窗口相对第三视界首次正面积时刻为 $[-8,3]M$。

每个正质量 Kerr–Schild 修正写成 $s_A(1,n_A)(1,n_A)^T$，$|n_A|=1$。相同的空间块 $\gamma=I+\sum s_A n_A n_A^T$ 正定，协变 shift 为 $b=\sum s_A n_A$。原 SKS 满足 $\det g=Q-1$，$Q=s_1s_2(1-n_1\cdot n_2)^2$。ADM-SKS 取 $\alpha^2=1/(1+\sum s_A)$，重建 $g_{00}=b^T\gamma^{-1}b-\alpha^2$。故 $\det g=-\alpha^2\det\gamma<0$。当 $n_A$ 平行时精确恢复单项形式，弱场下 $g_{00}=-1+\sum s_A+O(s^2)$。以上限于正质量、亚光速 boost、有限实数和正常 Kerr 坐标域，浮点实现仍检查行列式。

Hybrid 在 $Q\le0.3$ 保持原值，在 $Q\ge0.8$ 用 ADM。在开区间内，以五次平滑权重 $6u^5-15u^4+10u^3$ 混合两种 $\ln\alpha^2$，$u=(Q-0.3)/0.5$。仅在开区间求原值 $(1-Q)/\det\gamma$ 的对数。阈值由本轮选取，用于灵敏度试验。

## 字段和误差

- E01–04 的 limits.json 为解析对照。E05 的 scan.json 采用 $[-6,6]^3$ 单元中心，三档网格，11 个离散时刻。未覆盖连续时空或 $z=0$ 坐标盘。另有 c_control 同事件强场测试，使用 $64^2$ 两个平面 $z=0.125,0.5$，$x,y\in[-4,4]$，加双洞中点，排除任一中心距离不超过相应自旋长度绝对值的点。
- E06 使用[四维曲率](curvature.py)独立投影。以二阶中心差分在 33 点模板计算一二阶度规导数，解析对逆矩阵及 Christoffel 符号求导。约定 $R_{ij}=\partial_a\Gamma^a_{ij}-\partial_j\Gamma^a_{ia}+\Gamma^a_{ab}\Gamma^b_{ij}-\Gamma^a_{jb}\Gamma^b_{ia}$。由 [Gauss–Codazzi 投影](https://arxiv.org/abs/gr-qc/0703035)，$\mathcal H=2G_{nn}=2R_{nn}+R$，$\mathcal M_i=-R_{ni}$。单位法向 $n^\mu=-g^{\mu0}/\sqrt{-g^{00}}$。四列依次为 $\mathcal H,\sqrt{\gamma^{ij}\mathcal M_i\mathcal M_j},{}^{(4)}R,-\beta^x+\alpha\sqrt{\gamma^{xx}}$。前三者单位 $M^{-2}$，末列是法向沿 $x$ 的坐标特征速度。所有统计量先取绝对值，min_speed 等单列保留符号。
- constraints.json 对 $[-3,3]^3$ 的 $12^3$ 单元中心等坐标权重统计，common 为该步长三模型模板都合法的点，band 再限于混合带，repaired 为各自合法且原中心 $Q\ge1$ 的点。空集记 null。profile 用五档差分共同合法点，故与单档数量有别。没有通过丢弃无效点计算全域通过率。
- E07–08 见[视界实验](../horizons/README.md)。area 对同一时刻、二四六阶拟合，另用 12、18、24 个极角节点和两倍方位节点，积分 $dA=\sqrt{\det\gamma}\,|\nabla F|_\gamma r^3/(x\cdot\nabla F)\,d\Omega$。Kerr 控制必须用真实径向角，不能直接采用缩放球参数的等立体角权重。
- E09 在 $(0,0,0.5),(2,0,0.5),(4,0,1)$ 比较合并窗口两端 $t_\star\pm\delta$ 的四列差，导数半宽 $\delta/5$。E11 在 $[-4,4]$ 上 161 个等距点，$y=0,z=0.5$，半宽 0.01，独立改变阈值或起点。
- E10 的 rays.json 与 NPZ 采用欧拉相机 $(9,0,0.35)$，局域视线 $(-\cos\theta,\sin\theta,0)$，41 个方向均匀覆盖 $[-0.95,0.95]$ 弧度。沿用原引擎的四动量 RK4 和导数半宽，向过去最多 $36M$。ESCAPED 仅表示到达半径 $10M$ 的有限背景球，弦插值估时并重算最后一个分步。peak 为节点最大归一化零约束残差，energy 为终点法向测得能量，相机能量为 1。到时限标 CAUSAL_BOUNDARY_UNCERTAIN。模型无效、超时域和积分失败各有独立状态，EMISSION_HIT 与 CAPTURED_VALIDATED 本轮不触发。未对残差超标结果作捕获推断。
- midpoint 以 $+z$ 局域方向向未来积分 $32M$，复查中点逃逸假说。adaptive 使用约化哈密顿量和 DOP853，最大小步 $0.2M$，两档相对容差，绝对容差为相对的 1%。在距任一未收缩坐标盘（使用当前插值后的中心与自旋长度，忽略 boost 对盘的压缩）0.05M 处保守停机。该事件只表示坐标风险。
- E12 只用未进入拟合样本的原始轨迹时间点比较相对坐标向量，另读第三视界面积。数据同源、有相关性。无法给出独立 NR 体场误差。
