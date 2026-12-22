# Pyro · 三维浮力火焰原型

默认 CPU 双精度。NumPy 处理网格与文件，SciPy 求解压力，Numba 编译平流，OpenCV 用于实验成像。另有可选的 [OpenCL 单精度求解](#opencl-单精度求解)。安装与最小例子如下。

~~~sh
python -m pip install -r engines/pyro/requirements.txt
python -m rcr run pyro simulate --config engines/pyro/examples/plume.json
python -m rcr test pyro
~~~

[单瓣对照实验](../../experiments/pyro/fire_lotus/README.md)提供动态曲面输入和成像脚本。[研究笔记](../../docs/research/fire_lotus/README.md)记录参考实现。此处使用自定义简化模型。

## 状态与离散

静止冷场，立方域 $[0,1.6]^3$ 米，右手系，$z$ 向上，网格宽 $h=1.6/N$。常密度，无显式黏性。$F,H$ 是无量纲燃料和热量代理量，不对应实际燃料组分或开尔文温度。忽略氧气限制、体积膨胀、热传导及辐射反馈。设 $D_t=\partial_t+\mathbf u\cdot\nabla$，压力使用运动学压力。

$$
D_t F=S-9F,\quad D_t H=9F-4.8H,\quad
D_t\mathbf u=-\nabla p+8H\mathbf e_z+\mathbf a_s,\quad
\nabla\cdot\mathbf u=0 .
$$

两项速率单位为 $\mathrm{s^{-1}}$，浮力系数单位为 $\mathrm{m/s^2}$。每子步按以下顺序分裂，系数是视觉原型参数。

1. 格心标量和 MAC 面速度分别用旧速度回溯，一阶半拉格朗日、三线性插值。域外钳制到最近样本，顶部回溯越界的标量置零。会数值扩散，不保证燃料总量守恒。
2. 在子步中点插值源样点。令 $w_i$ 为输入权重，乘以 $\exp[0.85\sin(39x+17z+8t)\cos(43y-6t)+0.55\cos(29y+23z-12t)]$ 后归一化。坐标以米、时间以秒代入。此确定性纹理用于打破平滑分布，无随机种子。三线性沉积得到每格权重 $g$，域外份额丢弃。增加 $Q\Delta t g/h^3$，rate 为 $Q$，单位 $\mathrm{m^3/s}$。
3. 用样点位置差商加 jet 乘插值切向量作为目标速度。按相邻两格的沉积权重求面目标均值，权重和 $b>10^{-14}$ 时，向目标松弛 $1-\exp[-\min(1,0.22b/h^2)\Delta t/0.045]$。面积参数单位为平方米，时间参数为秒。cutoff 秒后关闭供给和松弛。
4. 燃料消耗量 $\delta=F(1-e^{-9\Delta t})$，更新 $F\gets F-\delta,\ H\gets H e^{-4.8\Delta t}+\delta$。施加面平均浮力。四侧及底部无穿透、切向自由滑移，顶部压力为零，可流入流出。
5. 求 $\Delta_h\phi=D\mathbf u^*$，更新 $\mathbf u=\mathbf u^*-G\phi$。压力冲量 $\phi$ 用水平 DCT-II、竖直 DCT-IV 对角化离散拉普拉斯，顶部幽灵压力取反。直接求解，无迭代容差。每帧记录子步最大绝对散度。

步长取帧剩余时间、关源剩余时间（供给期）、$1/(\mathrm{fps}\cdot\mathrm{substeps})$ 和 $\mathrm{cfl}\,h/V$ 的最小值。$V$ 取最大面速分量、供给期间的源速度分量上界和 0.01 m/s 中最大者。非有限散度或发射场报错，单帧超过 1000 子步终止。模拟持续 frames/fps 秒。

## 数据约定

### 可选细节控制

默认 advection=linear、confinement=0、guidance=0。新参数均可用 RCR 的 --set 覆盖。[单瓣实验](../../experiments/pyro/fire_lotus/README.md)中有组合示例。实现见 [detail.py](physics/detail.py)。

**平流**　advection=maccormack 时，令 $A_s$ 表示用当前冻结速度作步长 $s$ 的半拉格朗日回溯。对 $F,H$ 和三个交错速度分量分别计算

$$
q^*=A_{\Delta t}q,\qquad
q^{n+1}=\operatorname{clip}\left(q^*+\frac{q-A_{-\Delta t}q^*}{2},\min_D q,\max_D q\right).
$$

$D$ 为正向输运的出发点所在插值盒的八个旧样本。正反回溯中任一离开有效插值区时保留一阶预测，包括顶部外来冷场。限幅抑制过冲，不保证总量守恒或间断处二阶精度。

**局部速度引导**　guidance 为非负响应率 $\lambda$（每秒），独立于注入面原有的松弛。只在供给期间执行。在 $32^3$ 网格沉积与发射相同的归一化权重和加权目标速度，分别用标准差 0.05 m、每轴截断半宽 0.15 m 的高斯核卷积，边界补零。结果乘以 $0.05625\,\mathrm m^3/(0.05\,\mathrm m)^3$ 后插值到速度面，得到权重 $b$ 和向量 $\mathbf p$。仅在 $b>10^{-5}$ 的面上实施

$$
\Delta u_i=(1-e^{-\lambda\Delta t\min(1,b)})(p_i/b-u_i).
$$

引导区在不同分辨率下使用相同物理尺度。松弛后仍做压力投影，压力修正可以影响远处。速度目标是美术控制，不是流体边界条件。

**涡量增强**　confinement 为 $\epsilon$（每秒）。浮力更新后、压力投影前，对面速度做格心平均，中心差分求 $\boldsymbol\omega=\nabla\times\mathbf u$。令 $\mathbf g=2h\nabla|\boldsymbol\omega|$，取

$$
\Delta\mathbf u=\epsilon h\Delta t
\frac{\mathbf g}{\max(\|\mathbf g\|,10^{-12}\,\mathrm{s^{-1}})}
\times\boldsymbol\omega .
$$

外侧两层格心的增强冲量取零，内层冲量平均到相邻面。这一项可注入动能，不能作为真实湍流耗散的估计。Numba 对新核并行，可通过 NUMBA_NUM_THREADS 限制其线程数。分辨率达到 96 时压力变换使用 8 个 SciPy FFT 工作线程。

### OpenCL 单精度求解

[独立入口](gpu.py)读取已有的全时段 MacCormack 源配置，显式指定网格与 GPU 名称。依赖 OpenCL 驱动和 PyOpenCL（`python -m pip install pyopencl`），[完整命令与案例](../../docs/research/fire_lotus/lotus_layers.md#256³-流场)。默认 RCR 任务和 CPU 数据协议保持原样。设置环境变量 `PYRO_GPU` 为唯一的设备名子串后，`python -m rcr test pyro` 包含 GPU 投影与动态源短程对照，否则跳过这两项。

[GPU 求解器](physics/opencl.py)和[内核](physics/mac.cl)使用同一组控制方程、时间分裂、MAC 网格、上方出口与侧壁条件。仅支持 $N=16,32,64,128,256$。主机用双精度计算时间、供料和源插值。设备使用 FP32，三线性沉积通过原子比较交换累加，舍入次序可变，重复计算可能随湍流演化产生不同细节。每子步按最大面速度分量和源速度界限制时间步，非有限散度及速度统计触发异常。对照仅覆盖短程，不保证长时间逐点一致。

投影先计算 $d=h\nabla_h\cdot\mathbf u$，在紧凑的格心数组上求 $q=p\Delta t/h$，再从面速度减去相邻 $q$ 之差。离散拉普拉斯特征值沿横向为 $-4\sin^2(\pi k/(2N))$，竖直方向用 $k+1/2$ 代替 $k$。每根网格线用偶数正序、奇数逆序重排和复 FFT 实现余弦变换，横向使用 DCT-II 及其逆，竖向用未归一化 DCT-IV，逆变换的 $2/N$ 并入特征值除法。顶面法向速度加 $2q$。三个方向通过分块转置复用同一内核。

GPU 输出每帧保存 fuel、heat、emission、time、h；速度仅保留在显存参与后续计算，标量文件不能用作完整续算状态。GPU 的 metrics.csv 中 supply 统计沉积前的计划注入量，不能据此判断网格外损失。下面的完整输出说明适用于 CPU。

### 文件

**可选分组供给**　从[九瓣实验](../../experiments/pyro/fire_lotus/nine.md)开始，源 NPZ 可额外提供 group_ends[G] 与 group_gain[T,G]。两项须同时出现。group_ends 是连续样点分组的右开整数下标，严格递增，末项等于样点总数。每组在每个时刻都要有正的采样权重和。group_gain 是非负、有限的无量纲供给倍数，关闭一组时将对应倍数设为零。位置、输入权重、方向与倍数都按时间线性插值。

在子步中点，令 $\tilde w_i$ 为乘上纹理后的采样权重。对组 $g$ 中的样点，最终沉积权重为 $w_i=c_g\tilde w_i/\sum_{j\in g}\tilde w_j$。组注入率为 $Q c_g$，全域注入率为 $Q\sum_g c_g$，各组倍数之和无需为一。分组权重也用于速度松弛与局部引导。共用全局 cutoff。各组汇入同一组网格，无法在混合后按来源拆分发射量。旧文件省略两项时保留原有全局归一化，任务清单与 CLI 不变。

对于至少 20,000 个 FP64 样点和一维 FP64 权重，沉积使用 Numba 编译循环，逐偏移、逐样点的累加次序不变。其他输入继续使用 NumPy 参考路径。

source 省略时使用 $(0.8,0.8,0.2)$ 的点源。自定义 NPZ 含从零开始严格递增的 times[T]、points[T,M,3]、单位 tangent[T,M,3]、非负归一化 weights[T,M]。时间覆盖全程，相邻帧样点 ID 一致。

results/fields 每帧一份 NPZ，time 为帧末秒数，h 为米。数组按 $x,y,z$ 排列。fuel、heat、emission 为格心 $N^3$，原始发射代理量 $j=H^{1.45}(0.32+F)$。u、v、w 各自法向多一层面，单位 m/s。metrics.csv 记录每帧实际沉积量、标量体积分、发射加权高度、投影前后散度和帧末最大速度分量。验证包含解析平移、均匀介质积分、沉积矩、出口净通量、投影残差和跨步截断。未建立网格收敛阶或真实燃烧精度。
