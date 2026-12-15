# E25 / E27：共同 MOTS 与分通道过渡

此处比较冻结 ADM-SKS V1、15M 五次窗（`early`）和两种分通道七次窗（`staggered`、`staggered-kinematic`）。各通道、boost 规则以[首轮协议](../merger/README.md)为准。不改变默认引擎，也未证明这些候选面最外或是事件视界。

## 方法

### 共同曲面搜索

用原点为中心的星形曲面，求解切片内 `Theta_out=0`。每时刻使用球半径 0.65、1、1.35、1.7、2.15、2.7、3.5M；每个已通过筛查的前一时刻根也作回溯初猜。补充试验沿瞬时双洞轴取四个二阶球谐形变初猜。先用 L=5 筛查，初始球残差峰超过 0.15 时不进一步加密；相距不足 0.04M 的粗解合并。每个保留初猜继续至 L=8 和 12，两个独立角网格与两档度规差分均需满足最大外向膨胀小于 1e-5。最终在同一角网格上半径最大差小于 0.002M 时去重。各阶求解后均检验曲面半径在 $[0.08,8]M$ 的有限搜索范围内。
这不是由视界理论推出的上下界，而是为了区分实际近区闭合面与逃向无穷大、因 $\Theta_+\sim2/r$ 而出现的伪小残差。
增加或移动搜索范围、粗筛和有限初猜，都可能影响未发现的根；尤其不能排除偏心曲面和非星形曲面。无根的时刻只记为未解析。有明显不同候选时，可比较测试角网格上的径向包络，不把有限搜索解释为最外性证明。

### 稳定、面积和等效负能量

按 [Andersson、Mars、Simon](https://arxiv.org/abs/0704.2889) 的切片方向稳定性定义，出射零向量取 $k=n+s$。坐标径向扰动 $\delta r$ 的固有法向分量是 $(s_i u^i)\delta r$。在根上切向重参数化不改变零膨胀；将径向形状 Jacobian $A$ 与固有法向投影矩阵 $B$ 投影到实球谐基底，解 $Av=\lambda Bv$。采用最低实部的孤立实特征值，要求在独立角网格上模式严格同号。三级角阶 6、8、10，细化几何方向差分和线性化差分；符号不稳定或步/角联合变化较大时标未解析。Schwarzschild 单位质量控制给出 $M^2\lambda=1/4$。该诊断是切片局域稳定，不能用来分类光线终点。

在同一个候选面、固定局部能量 $-n\cdot k=1$ 上，比较两档 Ricci 中心差分。记录 $T^{eff}_{kk}=R_{kk}/8\pi$ 的面积权重分布、最小最大值、以及数值裕量为 $3|T_{h/2}-T_h|+10^{-10}$ 时仍为负的面积比例。此处裕量是误差敏感性筛查，不是严格误差界；$T^{eff}$ 不是真实物质。

局部连续管诊断将同一根作为 $t\pm\Delta t$ 的初猜，分别用 $\Delta t=0.2,0.1M$。如果三个根都通过残差筛查，报告以共同原点 star 形函数 $F=|x|-R(t,u)$ 计算的 $g^{\mu\nu}\partial_\mu F\partial_\nu F$、面积中心差分和内向膨胀。号差 $(-+++)$ 下，正的法向平方意味着管在该点为类时；只有足够远离零、两档符号一致时才作数值解释。有限时间的估计不证明全程曲面连续或唯一。负 $T^{eff}_{kk}$ 与面积下降可同时出现，但单项相关不能替代完整的剪切及通量守恒分析。

### E27 约束与光学

同一 Cartesian 网格、三档时空差分，用 E19 的共同域和各自有效域比较 $\mathcal H,\lVert\mathcal M\rVert,|R|,\epsilon_R$。另以相同相机模型坐标、48 条中心采样行像素、$52M$ 预算和 $0.14M$ 最大步长复算有限背景球交点。后者受选定视场和预算限制，未到达有限球不等于被捕获；真实 NR 光学参考缺失。未将各指标加权成一个“最佳分数”。

## 复现

~~~sh
python -m rcr test binary_black_hole
python -m experiments.binary_black_hole.horizons.mots_branches output/e25-full --part surfaces
python -m experiments.binary_black_hole.horizons.mots_branches output/e25-shapes --part surfaces --models adm-v1 early --times 893 895 898 --deformed
python -m experiments.binary_black_hole.horizons.mots_tube output/e25-tube
python -m experiments.binary_black_hole.horizons.mots_branches output/e27-curvature --part sweep
python -m experiments.binary_black_hole.horizons.mots_branches output/e27-optical --part optical
python -m experiments.binary_black_hole.horizons.mots_plot output/e25-full/report.json output/e25-full/stability.png
~~~

各运行用全新输出目录。matplotlib 仅用于绘图。实算采用 CPU FP64、单 BLAS 线程，原始样本与环境写入 JSON。未采用 NR 体度规。

## 实测：面积下降在局部重新求解后仍然存在

[局部管两档数据](results/e25-tube.json)。在 895、898、900M，对四模型分别用中央根重新求解两侧切片；24 组检查均满足外膨胀筛查，内向膨胀全为负。下列导数按 $\Delta t=0.1M$，两档最大差不超过 0.0075M：

| 模型 | 895M $dA/dt$ | 898M $dA/dt$ | 900M $dA/dt$ |
|---|---:|---:|---:|
| V1 | −2.605 | −2.430 | −0.284 |
| 15M | −2.351 | −1.075 | −0.089 |
| 分通道独立 boost | −3.963 | −0.457 | −0.152 |
| 分通道中心导数 boost | −3.793 | −0.556 | −0.163 |

在 895、898M，四组的两档 $g^{-1}(dF,dF)$ 在整个采样面积都为正，因此这段候选管为类时。V1 在 898M 的 outgoing $T^{eff}_{kk}$ 负号覆盖约 79% 面积（此处为符号原始计数，不是误差裕量筛查）。同根延拓与类时证据表明面积下降可以确实发生在近似度规的此分支，不是对相隔数个切片的两个面积读数误配就能解释。并未证明—尤其在更早时刻—不存在遗漏的其他分支，也未将负等效应力声称为面积下降的唯一来源。

## E27：没有同时赢过所有指标的窗口

[成对约束与曲率全表](results/e27-curvature.json) · [52M 同像素探针](results/e27-optical-line.json)。

| 模型 | 895M 核心原生 $\epsilon_R$ P99 | 898M 核心共同 $\epsilon_R$ P95 / P99 | 898M 到达有限球 / 48 | 同时到达者交点分量 RMS 对 V1/M |
|---|---:|---:|---:|---:|
| V1 | 48.65 | 2.715 / 26.43 | 19 | 0 |
| 15M | 59.92 | 1.143 / 8.23 | 19 | 0.654 |
| 分通道独立 boost | 77.04 | 1.006 / 5.95 | 19 | 1.334 |
| 分通道中心导数 boost | 63.11 | 0.974 / 4.70 | 17 | 1.087 |

898M 两盒共同覆盖均为 1728/1728，895M 核心共同覆盖 1664/1728，四组 ADM 原生均为 1728/1728。分通道减小了部分晚段残差，却让 895M 核心原生尾部和面积下降更严重；在同一像素上还改变有限球逃逸映射，没有独立真值说明变动方向是改善。保留 V1，用 15M 和中心导数 boost 版做配对的实验备选，不宣布生产窗，也不将任何有限预算未分类像素当作阴影。
