# 火莲花特效研究笔记 · 从动态花瓣到体积火焰

[普通莲花形态预演与开合验收](lotus_shape.md)

[双层九瓣自然火焰与莲心开关对照](nine.md)

[三瓣共同展开与根部旋流](triplet.md)

[128³ 单瓣细化与局部引导实测](single_petal_detail.md)

后续实验已完成，见 [E01 / E02 实测结果](E01_E02.md) 和 [复跑指南](../../../experiments/pyro/fire_lotus/README.md)。下文保留开发前的调研与设计。

基于 RCR @9f2c6e5。本文区分上游代码行为、独立数值检查和拟议实验。研究目标是原创火莲花，电影制作访谈不能确定具体求解器或镜头参数。四个公开项目均按源码快照阅读，未编译运行。下文链接固定到所读提交。

**最值得做的原型是单瓣连续发射。** 用可展开的薄曲面控制火焰从哪里出现，用曲面运动和沿瓣方向的喷速控制火舌起始运动。让火舌离开源区后自由上升。这个方案最容易辨别轮廓丢失发生在几何采样、速度投影、标量输运还是曝光环节。

## 1. 附件里的距离引导力为什么可能完全失效

设 $d$ 为到花瓣的局部有符号距离，$w$ 仅依赖 $d$，$k$ 为空间常数。固定任一时刻，有

$$
\mathbf f_g=-k w(d)d\nabla d=-\nabla\Phi,\qquad
\Phi(d)=k\int_0^d s w(s)\,ds .
$$

常密度不可压缩求解器用压力投影去掉梯度分量。设离散梯度为 $G$，散度为 $D=-G^*$，周期边界下 $P=I-G(DG)^\dagger D$。于是 $P(-G\Phi)=0$。距离随时间变化也不影响单步结论。直接离散乘积未必满足链式法则，开放边界、压力残差也可能留下速度。仅凭看到流动无法判定约束有效。开放薄片在边缘外也没有天然的全局内外之分，发射遮罩用无符号距离就够了。

### 已运行的投影对照

单位周期正方形上取环形源代替花瓣，半径 $0.25$，宽度参数 $0.08$。比较势梯度与沿圆环切向的向量场，用同一个前向差分梯度及其负伴随散度。指标为 $\|P f\|_2/\|f\|_2$，不是能量比。NumPy 2.2.6，双精度，无随机输入。

| 网格 | 负势梯度 | 环形切向场 |
|---|---:|---:|
| $32^2$ | $2.69\times10^{-16}$ | 0.998483 |
| $64^2$ | $2.19\times10^{-16}$ | 0.999619 |
| $128^2$ | $2.61\times10^{-16}$ | 0.999905 |

下方代码可独立复算。切向场按同一位置采样两个分量，离散散度并非严格为零。此对照只检查投影机制，不能预测三维花瓣的保形程度。

~~~python
import numpy as np
for n in (32,64,128):
 x,y=np.indices((n,n))/n
 d=np.sqrt((x-.5)**2+(y-.5)**2)-.25
 p=-.08**2*np.exp(-.5*(d/.08)**2)
 g=np.array([n*(np.roll(p,-1,i)-p) for i in range(2)])
 k=np.array(np.meshgrid(*([np.fft.fftfreq(n)]*2),indexing='ij'))
 G=n*(np.exp(2j*np.pi*k)-1)
 a=(abs(G)**2).sum(0);a[0,0]=1
 for f in (-g,np.array([y-.5,.5-x])*(-p)):
  F=np.fft.fftn(f,axes=(1,2))
  R=F-G*((G.conj()*F).sum(0)/a)
  print(n,np.linalg.norm(R)/np.linalg.norm(F))
print(np.__version__)
~~~

## 2. 四份实现各解决了什么

### 花瓣形变与发射位置

[3D Blooming Flower 的 main.js](https://github.com/waynezhanghci/3d-blooming-flower/blob/243e4383f044c672288069f54a6839ceb7e5579f/main.js#L85-L155) 用顶点着色器收窄、弯曲平面，[分层更新](https://github.com/waynezhanghci/3d-blooming-flower/blob/243e4383f044c672288069f54a6839ceb7e5579f/main.js#L327-L370) 把开放进度映射到弯曲与倾角。若只读取 CPU 侧原始顶点，火源会停留在未变形的平面上。RCR 应由同一个函数计算预览网格、发射点和速度。

Fire Pro 的 [MeshSurface.ts](https://github.com/dgreenheck/threejs-fire-pro/blob/c284f0b13ed2234752087b8dce24f0cb38854147/src/library/MeshSurface.ts#L62-L100) 针对刚性几何，用三角形累计面积分配确定性样点，样点数限制在 256 到 8192。[MeshSourceRasterizer.ts](https://github.com/dgreenheck/threejs-fire-pro/blob/c284f0b13ed2234752087b8dce24f0cb38854147/src/engine/MeshSourceRasterizer.ts#L97-L145) 把每个样点按三线性权重分给八个格心，以平均格面面积归一化，覆盖率截到 1，重叠的 flame 取最大值。它还按样点对象与面积缓存覆盖。原地修改坐标且面积不变可能复用旧覆盖。动态花瓣需要按形变更新覆盖，不能把截断后的遮罩当成守恒通量。

[Houdini Fluid Sourcing](https://www.sidefx.com/docs/houdini/dyno/fluid_sourcing.html) 提供了几何属性驱动源速度的工作流。建议把花瓣自身速度和相对喷速分别输出，以便冻结其中一项做对照。

### 燃烧、输运与压力

MantaFlow 的 [fire.py](https://github.com/tum-pbs/mantaflow/blob/1f380bb004709a69918acdffa0864034be9954f0/scenes/fire.py#L70-L110) 每个子步根据速度调步长，向密度、热量、燃料和反应场注入源，执行燃烧，输运标量和速度，处理出流、涡量增强与浮力，设置壁面条件并求压，最后重建火焰场。几个实现细节直接影响调试。

- [fire.cpp](https://github.com/tum-pbs/mantaflow/blob/1f380bb004709a69918acdffa0864034be9954f0/source/plugin/fire.cpp#L29-L90) 将燃料更新为 $F'=\max(0,F-b\Delta t)$。有燃料时反应量按剩余燃料比例缩放。正反应量的平方根给出 flame。示例在压力求解前临时借用 flame 存燃料加权的涡量强度，导出要放在 updateFlame 之后。heat 没有给出开尔文标定，直接代入普朗克公式缺少依据。
- [advection.cpp](https://github.com/tum-pbs/mantaflow/blob/1f380bb004709a69918acdffa0864034be9954f0/source/plugin/advection.cpp#L242-L320) 对 MacCormack 校正设置限幅，交错速度有专门处理。单瓣边缘很薄，比较一阶与校正输运时同时记录负值、峰值和标量总量。限幅不保证全局守恒。
- [pressure.cpp](https://github.com/tum-pbs/mantaflow/blob/1f380bb004709a69918acdffa0864034be9954f0/source/plugin/pressure.cpp#L455-L520) 分离右端构造、压力系统求解、速度校正。应保存投影前后散度和速度增量。Fire Pro 的 [FluidSimulation.ts](https://github.com/dgreenheck/threejs-fire-pro/blob/c284f0b13ed2234752087b8dce24f0cb38854147/src/engine/FluidSimulation.ts#L1480-L1525) 可参考 GPU 压力求解的调用位置。稀疏块管理等到网格占用率有实测数据后评估。

### 形态控制与细节

[Stable Fluids 的二维 solver.cpp](https://github.com/ohjay/stable_fluids/blob/a9276928e404c02b75daed4704a6c0703ed33a0f/2D/solver.cpp#L260-L376) 在速度步用平滑后的当前密度乘以目标密度的相对空间差分，目标面均值为零时跳过。标量步另有 gather 迭代。当前密度的空间变化使驱动力有机会保留旋度。若只在开启 gather 时轮廓改善，应单独报告标量重分布的贡献。

MantaFlow 的 [PD_fluid_guiding](https://github.com/tum-pbs/mantaflow/blob/1f380bb004709a69918acdffa0864034be9954f0/source/plugin/fluidguiding.cpp#L294-L354) 接受目标速度和权重，在迭代中结合压力求解。它适合比较大尺度运动控制。[waveletTurbulence.py](https://github.com/tum-pbs/mantaflow/blob/1f380bb004709a69918acdffa0864034be9954f0/scenes/waveletTurbulence.py#L121-L146) 在细网格速度上加入带权多尺度噪声，随后输运细网格密度。该示例没有证明细网格燃烧和压力也得到同等分辨率的求解。

### 发光与遮挡

Fire Pro 的 [volume-march.wgsl](https://github.com/dgreenheck/threejs-fire-pro/blob/c284f0b13ed2234752087b8dce24f0cb38854147/src/engine/shaders/volume-march.wgsl#L257-L263) 对单段内常量源项做解析积分。设 $j$ 为单位路径长度贡献的线性辐亮度，$\sigma_t$ 为消光系数，$\tau=\sigma_t\Delta s$。从相机向远处累积，初值 $L=0,T=1$。

$$
L\gets L+Tj\Delta s\,\frac{1-e^{-\tau}}{\tau},\qquad
T\gets T e^{-\tau}.
$$

源码在 $\tau<10^{-3}$ 时使用 $1-\tau/2+\tau^2/6$，避免小量相减。最后加上 $T L_{\rm bg}$。对均匀介质改变采样步长应得到相同结果，真空极限的发射增量是 $Tj\Delta s$。多瓣互相穿插时，在同一采样点累加各层的发射与消光后积分。把独立渲染的二维亮度图直接相加会漏掉前瓣对后瓣的遮挡。原型忽略散射，发光颜色映射、曝光和辉光分别记录。

## 3. RCR 单瓣实验设计（待实施）

取 $z$ 轴向上，长度单位米，时间单位秒。用水平径向和方位向单位矢量 $\mathbf e_r,\mathbf e_\theta$，令 $u\in[0,1]$ 从根到尖，$v\in[-1,1]$ 横跨花瓣。下面给出一个可独立实现的运动源，$L,W,H,B,C$ 均为长度，$a(t)$ 为从 0 到 1 的平滑开放进度。

$$
\mathbf X=\mathbf X_0+La(t)u\,\mathbf e_r+
Wv\sin(\pi u)\,\mathbf e_\theta+
[Hu-Ba(t)u^2+Cv^2\sin(\pi u)]\,\mathbf e_z .
$$

使用固定参数样点，按 $\|\partial_u\mathbf X\times\partial_v\mathbf X\|\Delta u\Delta v$ 更新面积权重。根尖处跳过零面积样点。以固定总注入率 $Q$ 做对照时，面积权重归一化后乘 $Q\Delta t$，分摊到体素后除以体素体积得到浓度增量。记录越界损失。若另测固定单位面积通量，明确标出总注入率随展开变化。

源区目标速度为 $\mathbf u_s=\partial_t\mathbf X+U\partial_u\mathbf X/\|\partial_u\mathbf X\|$。将其采到交错网格面，以局部遮罩 $m\in[0,1]$ 和响应时间 $t_r>0$ 做松弛，$\Delta\mathbf u=(1-e^{-m\Delta t/t_r})(\mathbf u_s-\mathbf u)$，随后投影。离开源区取 $m=0$。喷速与松弛都是美术控制。切向速度仍可能被投影削弱，需测量。

| 实验 | 只改变什么 | 判断依据 |
|---|---|---|
| E01 几何 | 静止、半开、全开及连续展开 | 叠加网格与体素切片，核对瓣尖轨迹、沉积质心及注入总量 |
| E02 单瓣 | 固定几何动画，比较 $U=0$ 和沿瓣喷射 | 固定相机与曝光，保存正侧视图、原始发射场和速度。关源后检查火舌能否脱离 |
| E03 引导 | 同一注入下比较无额外引导、势梯度、目标速度松弛 | 记录投影后相对基线的速度差、散度及距瓣面固定物理厚度内的发射占比，同时看外部火舌高度 |
| E04 细节 | 粗网格、粗网格加细节、直接细网格 | 固定物理源宽和输出时刻，分列求解与渲染耗时、峰值内存、轮廓及时间闪烁 |

每组保留相同初态、边界、种子和采样位置。建议静止冷场起步，顶部开放，侧面和底面明确记录边界条件。步长同时限制流体和移动源的单步位移。独立做步长减半与网格加密。若 E02 轮廓已足够稳定，E03 只作对照，避免多余的保形控制。

### 接入位置

遵循[组件协议](../../architecture/README.md)和[引擎模板](../../../templates/engine/README.md)。建议通用流体引擎只接收源场、速度、边界与求解参数。花瓣生成器和 E01–E04 输入放在实验目录，整花时间轴放在制作目录。复用 [runner.py](../../../rcr/execution/runner.py) 记录运行信息，用 [projection.py](../../../pipelines/imaging/projection.py) 的 perspective 和 write_exr 输出相机方向对应的线性图像。体素场另存二进制数据，注明轴序、原点、间距、时间及精度。

本轮未新增引擎、依赖、配置或影片。没有三维计算、显卡性能或成片质量数据。上游代码仅供阅读，移植前逐文件核对许可。
