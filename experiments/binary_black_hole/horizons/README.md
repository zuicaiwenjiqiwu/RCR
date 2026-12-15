# E07 与 E08，候选度规的闭合面和零生成元

从仓库根目录使用[引擎环境与数据](../../../engines/binary_black_hole/README.md)，命令如下。重复实验请加 --output 指定新目录。

~~~sh
python -m experiments.binary_black_hole.horizons.run
~~~

默认写入 output/bbh-horizons。report.json 记录样本摘要、拟合系数、优化器退出原因、残差及步长对照。每种模型的 NPZ 含降序坐标时 t 和状态 y[时间,方向,6]，末轴为 $(x^i,p_i)$，粗步长数组带 coarse_ 前缀。基准使用 Python 3.13.5、NumPy 2.2.6、SciPy 1.16.2、CPU FP64，无随机采样。$G=c=M=1$，$t_c=898.711912089024$ 来自原始数据，未由本实验反推。模型采用 Candidate 默认值。

## E07

沿用 [Thornburg 的星形面假设](https://arxiv.org/abs/gr-qc/0306056)。AHFinderDirect 是 Cactus 模块，此处直接对批量度规做低阶最小二乘试验，未运行该模块。令 $r=|x-C|$，$u=(x-C)/r$，采用赤道反射对称面

$$
F=r-\sum_{k=0}^{4}\sum_{i=0}^{k}c_{ki}u_x^iu_y^{k-i}=0.
$$

系数按 $k,i$ 递增排列。独立搜索取各自中心和静止 Kerr 外根为初始球半径，共同搜索取原点和 $1.8M$。正半径仅在采样点检查。记 $s_i=D_iF/|DF|_\gamma$，则

$$
K_{ij}=\frac{D_i\beta_j+D_j\beta_i-\partial_t\gamma_{ij}}{2\alpha},
\qquad \Theta_+=(\gamma^{ij}-s^is^j)
\left(\frac{D_iD_jF}{|DF|_\gamma}-K_{ij}\right).
$$

度规一阶导数用半宽 $10^{-4}M$ 中心差分。方向基函数在单位球上以 $10^{-4}$ 做中心差分，一阶和二阶导数分别按 $1/r,1/r^2$ 缩放。采用 8 个 Gauss–Legendre 余弦节点和 16 个等距方位角，最小化未加权膨胀率平方和。SciPy least_squares 最多 18 次主函数评估，终止容差 $10^{-8}$，终止本身不判定找到视界。任何评估遇到无效度规或非正采样半径则停止该次搜索。

独立 $18\times36$ 网格的 $\max |M\Theta_+|$ 如下。解析残余 Kerr 椭球给出 $6.65\times10^{-9}$，同一度规四阶曲面拟合给出 $1.31\times10^{-3}$，表明曲面表示和拟合误差不可忽略。

| 搜索 | SKS | ADM | hybrid |
|---|---:|---:|---:|
| A，450 | 0.00946 | 0.000601 | 0.0158 |
| B，450 | 0.0184 | 0.00274 | 0.0697 |
| A，890 | 无效度规 | 1.26 | 2.33，达到评估上限 |
| B，890 | 无效度规 | 0.556 | 0.931 |
| 共同，$t_c-4$ | 0.00275 | 0.00302 | 0.00275 |
| 共同，$t_c-2$ | 0.00204 | 0.00209 | 0.00204 |
| 共同，$t_c$ | 0.000960 | 0.000961 | 0.000960 |

890 的独立面均未解析。低残差仅支持候选边缘外陷面，尚未检查角阶收敛、最外性、稳定性和共同面首次形成时间。不同模型残差大小不能衡量物理真实性。

## E08

参考 [Cohen、Pfeiffer 与 Scheel 的反向生成元方法](https://arxiv.org/abs/0809.2628)。在 $t_c+5$ 取残余 Kerr 外根 $r_+=M_f+\sqrt{M_f^2-a_f^2}$，椭球半轴 $A=(\sqrt{r_+^2+a_f^2},\sqrt{r_+^2+a_f^2},r_+)$。对上述 128 个方向取 $x^i=A_i u_i,\ p_i=u_i/A_i$（无求和）。未来向零条件给出

$$
\mathcal H=-p_t=\alpha\sqrt{\gamma^{ij}p_i p_j}-\beta^i p_i,\qquad
\dot x^i=\partial_{p_i}\mathcal H,\quad
\dot p_i=-\partial_i\mathcal H .
$$

以坐标时反向 RK4 至 $t_c-8$，空间导数半宽 $10^{-4}M$。任一生成元或差分点无效时整组停止，保留已完成步。三组均走完。纯 Kerr 段 $\max|\sum_i(x^i/A_i)^2-1|$ 在步长 $1/8,1/16$ 下分别为 $3.50\times10^{-8},2.21\times10^{-9}$。全段同步时刻最大欧氏位置差为 SKS 和 hybrid 的 $3.31\times10^{-7}M$、ADM 的 $3.41\times10^{-7}M$。

这些差值仅检查离散轨迹对步长的敏感性。未进行角向细化、焦散检测、生成元交叉剔除或更早时刻分裂追踪。SKS 局部号差失效还限制全局因果解释。不能据此确定事件视界拓扑、真实 NR 视界或相机光线捕获状态。
