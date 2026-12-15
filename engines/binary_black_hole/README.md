# 双黑洞混合模型

[三种度规的因果结构实验](../../experiments/binary_black_hole/causal/README.md) · [结果与验收](../../docs/research/binary_black_hole/causal_results.md)。候选度规只在独立实验启用，默认 probe 仍为原始 SKS。

可独立运行的 CPU FP64 诊断引擎。采用同一份 Einstein Toolkit 数值演化约束后牛顿旋近、晚期相对运动和残余 Kerr 参数。光线所见的几何是半解析近似。完整数值度规导入路线仍受[原始数据条件](../../docs/research/binary_black_hole/feasibility_report.md)限制。

在仓库根目录执行

```sh
python -m pip install -r engines/binary_black_hole/requirements.txt
python -m rcr info binary_black_hole
python -m rcr run binary_black_hole probe --config engines/binary_black_hole/examples/probe.json
python -m rcr test binary_black_hole
```

默认 time 为相机事件 $903M$，duration 为坐标回溯时长 $16M$，steps 为 128，需为 4 的正整数倍。可追加 `--set time=500 --set steps=256`。诊断段需给中心差分留出时间余量。输出 orbit.csv 给出过渡前的两中心轨道与两种权重（合并段实际中心另乘 $1-W$），ray.csv 为最细步长的坐标、协变动量、局域能量和残差，psi4_22.csv 为原始有限半径曲率模式，validation.json 汇总误差和失效网格数。模型不判定捕获，不生成成片。

## ADM-SKS 研发与光学集成

[第五轮 E34–E39 物理与电影光学诊断](../../experiments/binary_black_hole/adm_sks_round5.md) · [第四轮 E29–E33 验收与复现](../../experiments/binary_black_hole/adm_sks_round4.md) · [第三轮诊断与复现](../../experiments/binary_black_hole/adm_sks_round3.md) · [第二轮光学集成](../../experiments/binary_black_hole/adm_sks_round2.md) · 第一轮实验冻结原 ADM-SKS V1；原有 `probe` 仍使用原始 SKS。新增实验各自复用同一数据样本与基准，详情见[复现与验收总表](../../experiments/binary_black_hole/adm_sks_round1.md)。第四轮增加高阶拓扑诊断，但尚未确认共同事件视界；不推进生产镜头，也不求解完整的爱因斯坦场方程。

## 数值来源与重建

[Wardell、Hinder、Bentivegna 2016，Zenodo 155394 v1](https://zenodo.org/records/155394)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。[案例与各模拟组件引用](https://einsteintoolkit.org/gallery/bbh/index.html)。附带样本是衍生子集，固定原始 tar.xz 的 SHA-256，按时间重排 6 段数据。保留穿刺点平面坐标（$t\le800M$ 每八行取一行，之后原频率至共同视界后约 $10M$）、第三视界首次面积为正和末行的面积、自旋、质量，以及所有 3088 个半径 100 的 $\Psi_{4,22}$ 样本。曲率未积分为应变，剔除 $t\le300M$ 后取模长峰值仅供诊断。提取坐标时含传播延迟，不与共同视界时刻直接对齐。

可按[数据审计说明](../../experiments/binary_black_hole/data_audit/README.md)取得原包，执行以下命令生成新的样本，目标文件须不存在。

```sh
python -m engines.binary_black_hole.datasets.extract output/bbh-g0-recheck/GW150914_28.tar.xz output/gw150914-rebuilt.npz
```

## 轨道

$G=c=M=1$，质量分数 $m_i=(36,29)/65$，沿 $z$ 的无量纲自旋 $(0.31,-0.46)$。$x=\Omega^{2/3}$，$\eta=m_1m_2$。取[准圆轨道频率演化](https://arxiv.org/pdf/1108.1826#page=3)的 1.5PN 截断，含自旋轨道项，

$$
\dot x=\frac{64}{5}\eta x^5\left[1-\left(\frac{743}{336}+\frac{11\eta}{4}\right)x+
(4\pi-\beta)x^{3/2}\right],\quad
\beta=\frac1{12}\sum_i(113m_i^2+75\eta)\chi_i,\quad \dot\phi=x^{3/2}.
$$

在 $450M$ 匹配穿刺点相对极角及三次样条角速度，取 $r=1/x+C$ 匹配坐标间距。用 DOP853 双向积分至 $-1000M$ 和 $550M$，相对、绝对容差分别为 $10^{-11},10^{-13}$。在 $[350,550]M$ 对间距、展开相位按 $S(s)=s^3(10-15s+6s^2)$ 过渡到数值轨道，$s$ 为截至 $[0,1]$ 的区间进度。质心取原点，按牛顿质量比例划分中心。速度由 PN 方程、三次样条及匹配权重的导数按乘积法则计算。此处穿刺点坐标到 Kerr–Schild 坐标的识别和常量径向修正均为经验近似。匹配窗内的偏差包含规范效应，不能当作独立精度验证。

## 时空与合并

参考 [Combi 与 Ressler 第 II 节、附录 A](https://arxiv.org/html/2403.13308v2)和[作者代码](https://zenodo.org/records/10841021)的 SuperposedBBH.c。已核对源码压缩包 MD5 为 ecc4d1268342520f29e4537d5f3ab183。独立实现平行或反平行自旋特例，未调用 CBwaves 4PN，未采用源码中的人工质量调整或坐标截断。号差 $(-+++)$，每项在瞬时静止系中计算。令 $D=\mathbf x-\mathbf c$，$\Gamma=(1-v^2)^{-1/2}$，$\mathbf X=D+\Gamma^2\mathbf v(\mathbf v\cdot D)/(\Gamma+1)$。以 $(X,Y,Z)$ 表示其分量，

$$
b=X^2+Y^2+Z^2-a^2,\quad R^2=(b+\sqrt{b^2+4a^2Z^2})/2,\quad
H=\frac{mR^3}{R^4+a^2 Z^2},
$$
$$
l=\left(1,\frac{RX+aY}{R^2+a^2},\frac{RY-aX}{R^2+a^2},Z/R\right),\qquad
g=\eta_{\rm flat}+\sum_A 2H_A(\Lambda_A^Tl_A)(\Lambda_A^Tl_A)^T .
$$

$\Lambda$ 为从全局坐标到静止系的瞬时洛伦兹变换，忽略加速度对雅可比的修正。按论文 II.4 插值各项参数。设 $t_c$ 为第三视界首个有效样本，$W=S((t-t_c+8)/11)$。每项质量趋向 $M_f/2$，自旋长度从 $a_i=m_i\chi_i$ 趋向相同的 $a_f=J_f/M_f$，位置和 boost 速度分别乘 $1-W$。末态两项合为一个 Kerr。末态参数来自最后一行准局域测量，忽略反冲。过渡中的单项不能解释为独立 Kerr 黑洞。中心收缩与 boost 独立指定，后者未含 $\dot W$ 项。该窗口及五次权重是本项目选择，未复现论文的光环接触条件。未模拟近区铃宕扰动。

## 光线与验证边界

采用切片法向 $n^\mu=-g^{\mu0}/\sqrt{-g^{00}}$ 和空间度规 Cholesky 逆矩阵的行构成标架。相机事件在 $(16,4,5)M$，局域视线 $s=(-1,0,0)$。取未来向 $k=n-s^ie_{(i)}$，$p=gk$，对坐标时作负步长 RK4，每个子步重新求动态度规，

$$
\frac{dx^i}{dt}=\frac{k^i}{k^0},\quad
\frac{dp_\mu}{dt}=\frac{k^\alpha k^\beta\partial_\mu g_{\alpha\beta}}{2k^0},
\quad k=g^{-1}p,\qquad
\epsilon=\frac{|p_\mu k^\mu|}{(-p_\mu n^\mu)^2}.
$$

四个导数均用 $10^{-4}M$ 半宽中心差分。比较四分之一、二分之一和完整步数。最细段目标 $\max\epsilon<10^{-7}$，初始标架残差 $<10^{-8}$。固定差分间隔和模型误差会限制收敛。积分只到指定时刻，不能据此判定阴影。

空间块正定，故要求 $\det g<0$。独立扫描 10 个时间、4 层高度，每层 $96^2$ 点，$x,y$ 为 $[-6,6]$ 等分单元中心。发现若干非洛伦兹区域，未证明其被视界包围。遇非有限值、坐标盘、错误号差或时间越界时中止该诊断，严禁将其涂黑。网格失效比例不等于图像失败率。后续须验证捕获边界、插值窗敏感度、更多相机方向和独立数值场对照。
