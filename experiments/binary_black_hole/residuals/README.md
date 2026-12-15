# E13–E15：固定 ADM-SKS V1 的场方程残差

以 `26a2ca5` 的 [Candidate](../../../engines/binary_black_hole/physics/candidates.py) 为基准，原始 SKS 与 ADM-SKS 使用同一轨迹、同一合并窗 $[t_c-8,t_c+3]M$，不修改默认引擎。几何单位 $G=c=M=1$，笛卡尔坐标，$(-+++)$，均为模拟坐标时。所用 [Einstein Toolkit 轨道及残余参数](../../../engines/binary_black_hole/README.md) 并非 NR 体度规。这里计算候选几何的真空残差，不演化爱因斯坦方程。

从仓库根目录运行（每次使用新目录；绘图另需 matplotlib，或移除 `--plot`）：

~~~sh
python -m pip install -r engines/binary_black_hole/requirements.txt
python -m rcr test binary_black_hole
python -m experiments.binary_black_hole.residuals.run output/scan --plot
python -m experiments.binary_black_hole.residuals.run output/scan24 --n 24 --plot
~~~

快速检查可指定 `--n 4 --times 875 910`。未用随机抽样。九时刻各在 $[-3,3]^3$ 的等距单元中心取样，默认每轴 12 点复现 [E06](../causal/README.md)，也允许每轴 4 至 32 个偶数点。差分半宽 $h/M=0.04,0.02,0.01,0.005,0.0025$ 不等于采样间距。每个点 33 个模板位置，在时空四方向做二阶中心差分，包括混合导数。复用 [Ricci 算子](../causal/curvature.py)，以三维、四维两种输入分别计算几何。无意跨越 $z=0$ 的坐标盘，实际默认最低 $|z|=0.25M$，24 档为 $0.125M$；故不能直接推断赤道面或奇点极限。

## E13：为何改善，何时恶化

遵循 [3+1 分解及 Gauss–Codazzi 关系](https://arxiv.org/abs/gr-qc/0703035)，用 $K_{ij}=(D_i\beta_j+D_j\beta_i-\partial_t\gamma_{ij})/(2\alpha)$，$\mathcal M_i=-R_{ni}$。两模型有相同的 $\gamma,\beta_i$，故在 SKS 也合法的域上：

$$
f=\alpha_S/\alpha_A,\quad K^A_{ij}=fK^S_{ij},\qquad
D_i\ln\alpha=\tfrac12\left(g^{ab}\partial_i g_{ab}-\gamma^{jk}\partial_i\gamma_{jk}\right).
$$

设 $X=K_S^2-K^S_{ij}K_S^{ij}$，$\mathcal H_A={}^3 R+f^2 X$。于是

$$
\mathcal H_A^2-\mathcal H_S^2=(f^2-1)X[2\,{}^3R+(1+f^2)X].
$$

当 $0<f<1$，右端后两个因子同号才改善。若原本 $X$ 恰好抵消空间曲率，削弱它反而扩大残差。对动量，

$$
\mathcal M^A_i=f\mathcal M^S_i+U_i,\qquad
U_i=(\partial_j f)(K^j{}_i-\delta^j_iK)_S.
$$

$U_i$ 的方向和大小决定它会抵消还是放大缩放项，不能只靠 $f$ 判断。检查直接四维投影和重构量之差是代数自洽检查；二者共享度规导数，不是两个独立的物理测量。

## E14：完整局域张量

固定观察者 $e_0^\mu=-g^{\mu0}/\sqrt{-g^{00}}$，空间标架取 $\gamma=LL^T$ 后 $L^{-1}$ 的三行，时间分量为零。将 Ricci 投影到标架，保留全矩阵以便检查对称误差。$\epsilon_R=M^2\sqrt{\sum_{a,b}R_{(a)(b)}^2}$ 是欧氏分量范数，不是洛伦兹不变量。$T^{\rm eff}=G/(8\pi)$ 是模型误差表示，$\rho_{\rm eff}=\mathcal H/(16\pi)$，不是实际物质。使用 $k=e_0\pm e_i$ 的六个方向计算 $R_{kk}$，不能由这六个方向断言所有零方向都满足某种能量条件。

## E15：输出与边界

- `fields_<t>.npz`：`axis` 为三个坐标轴的共同坐标，前 3 维按 x、y、z 排列；`h` 给出五个半宽。每种模型带 `sks_` 或 `adm_` 前缀。最细档 `flags` 是位掩码：1 中心盘或非有限值，2 中心签名失效，4、8 分别为邻点上的同类问题。`all_flags` 最后一维对应五档。无效残差保留 NaN；`det_g` 在中心仍可计算时保留。未处理的数值异常直接中止，不静默置零。
- `R3, K_trace_sq, K_contract, H_adm` 为约束分解，`H, momentum, momentum_norm` 为四维投影，动量协向量使用坐标基。`Ricci, Einstein, T_eff, Rkk_axes` 在局域标架中，轴顺序 $+x,+y,+z,-x,-y,-z$。`f, grad_f, momentum_scaled, momentum_extra, H_prediction` 等双模型量只在最细档共同有效时有定义。`last_Ricci_delta` 是末两档局域张量之差的范数。
- `summary.json`：`all_fine` 是各自最细模板，`common` 是两模型五档交集，`band` 再取 $0.3<Q<0.8$，`repaired_domain` 为 $Q\ge1$ 上仍可计算的点，不作为改善对照。`p95` 为坐标等权绝对值分位；`proper_mean/proper_p95` 用 $\sqrt{\det\gamma}$ 加权，后者取累计权重达到 95% 的首个值。变化计数是逐点直接比较，不代表有统计显著性。各级张量差的中位数比值取 $\log_2$ 估算收敛阶，不使用近零真值作分母。
- `exterior` 掩码为 -1 未知、0 内部或边界、1 外部。450M 仅给出 [E07 的两个低阶候选曲面](../horizons/README.md) 外侧，按模型各自算，不能当作真实视界；910M 使用严格 Kerr 椭球外侧。其余时刻没有经过验证的动态边界，统计为 null，不做坐标半径替代。第二轮应以经收敛验证的曲面补充这些统计。
- `residuals.png` 为最靠近赤道的正 z 层，红色为非法模板。两种度规使用各自固定的切片法向标架，因此对比并非相同四速度上做的观测。保留完整数组可供下一轮叠加候选视界，不设武断的“物理可信”阈值。

## 本轮实测

[12³ 汇总](results/grid12.json) · [24³ 汇总](results/grid24.json) · [24³ 切片](results/residuals.png)。云端 Linux、CPU FP64、NumPy 2.3.5、SciPy 1.17.0，单 BLAS 线程。九时刻五档计算与保存分别约 11.2 秒、77.8 秒（不含绘图）；数据摘要与环境见各 JSON。完整体数组按上述命令重建，未入库。

在 $875M$、$0.3<Q<0.8$、两模型五档都有效的点上，坐标等权第 95 百分位如下；支撑集包含视界状态未知的点。

| 网格 | 点数 | $\lvert\mathcal H\rvert$，S→A | 动量范数，S→仅乘 f→A | $\epsilon_R$，S→A | Hamiltonian 变差点数 |
|---|---:|---:|---:|---:|---:|
| 12³ | 96 | 1.443→0.384 | 2.690→1.538→0.226 | 8.694→1.246 | 38 |
| 24³ | 692 | 3.204→0.599 | 4.572→2.653→0.404 | 17.854→1.824 | 262 |

两档中每个带内点的 $|f\mathcal M_S+U|$ 都小于 $|f\mathcal M_S|$，说明动量改善还依赖梯度项的方向抵消。去掉带限制，24³、875M 的共同域中有 2756/13614 点动量残差反而增加。注意比较的是每组各自计算的分位数，不可把分位数当作可相加的分量。下列代码可用 `fields_875.npz` 独立复核中间一列：

~~~python
import numpy as np
with np.load("output/scan24/fields_875.npz") as d:
    band = d["common"] & (d["q"] > .3) & (d["q"] < .8)
    scaled = (d["f"] * d["sks_momentum_norm"])[band]
    print(np.percentile(scaled, 95), (d["adm_momentum_norm"][band] < scaled).sum())
~~~

24³ 的两模型共同域：每时刻 13824 个中心，表中分位数均为坐标等权，最后一列为 ADM 末三档的局域 Ricci 张量差中位数收敛阶。

| 时刻/M | 共同点 | 中心 Q≥1 | SKS εR p95 | ADM εR p95 | 阶 |
|---:|---:|---:|---:|---:|---:|
|450|13822|0|0.0953|0.0881|2.0002|
|700|13814|8|0.2083|0.1579|1.9996|
|800|13774|32|0.6000|0.3303|1.9999|
|850|13734|68|0.9756|0.4285|1.9999|
|875|13614|186|1.2572|0.3887|2.0003|
|890|13618|172|0.7931|0.4609|2.0000|
|895|13750|58|0.3349|0.2515|1.9998|
|900|13824|0|0.06034|0.06027|2.0000|
|910|13824|0|1.237e−5|1.237e−5|2.0000|

24³ 的 ADM 各档无非法模板；最细档共同域的 $K,\mathcal H,\mathcal M$ 关系最大偏差分别低于 $2\times10^{-15},7\times10^{-10},2.2\times10^{-9}$。910M 严格 Kerr 外侧的 $\epsilon_R$ 第 95 百分位约为 $1.81\times10^{-6}$。二阶差分收敛不代表场方程残差消失，也不代表强场尾部分布已对空间采样收敛：两档带内分位数变化明显，后续需加密高 Q 和近盘区域，再叠加可信的动态视界，才能讨论视界外物理有效性。
