# RCR · 相对论电影渲染引擎 0.4

OpenCL 后端支持 NVIDIA 和 Intel GPU。运行 `npm run gpu` 输出 1080p 双精度静帧，`npm run gpu:preview` 输出 144 帧单精度 PNG 序列，`npm run gpu:test` 校验数值。安装、性能口径与误差见 [GPU 手册](GPU.md)。

M08–M12 已接入动态环境光、Blender Cycles、线性合成、按帧缓存和成片核验。运行 `npm run hero` 生成可编辑的观测舱场景和第 48 帧，`npm run hybrid` 生成六秒预览，`npm run verify` 运行测试与方向校准。新增依赖见 [混合渲染手册](STAGE4.md)。

第三阶段已接入 Kerr 成像、光束采样和辐射色彩。用 Node.js 22.2+ 运行完整项目。执行 `npm run still` 生成一帧 1280×720 PNG 和线性 HDR PFM。详见 [M05–M07 使用与验证](STAGE3.md)。

M01–M04 提供从 JSON 场景到逐帧相机事件的计算管线。Node.js 22+，开发验证使用 24.18.0。无第三方运行依赖，无需安装 npm 包。项目内的 src/vendor/kerr.js 来自 General Relativity Laboratory 的 kerr.js，保留了用到的计算函数，RK4 增加可注入导数。文件头记录原件 SHA-256。迁移项目时只需复制 RCR。

## 运行

~~~powershell
node --test
node cli.js examples/flyby.json output/flyby.json
~~~

第二条命令会创建输出目录并覆盖同名结果。示例采用假设的黑洞参数，24 fps，6 秒，共 144 个采样点。输出 JSON 是相机数据，可用 render.js 转为图像。

## M01 · 单位和数据协议

入口为 src/index.js。场景版本 rcr.scene/1，帧序列版本 rcr.sequence/1。读写序列用 decodeSequence(text) 和 encodeSequence(seq)，校验版本、单位、帧号、镜头内时序、相机和标架。使用双精度数，跨语言交换请保留可往返的精度。

采用 $G=M=c=1$，号差 $(-,+,+,+)$。massSolar 表示中心天体引力参数与 [IAU 2015 B3 标称太阳引力参数](https://www.astronomy.ohio-state.edu/pogge.1/Ast2292/Docs/NominalConstants.pdf) 的比值。units(massSolar) 给出一个长度单位对应的米数 lengthM 和一个时间单位对应的秒数 timeS。

$$
\mu = \mathrm{massSolar}\times 1.3271244\times10^{20}\ \mathrm{m^3\,s^{-2}},\qquad
\ell_M=\mu/c^2,\quad t_M=\mu/c^3.
$$

每帧含 frame（从 0 开始）、filmTime（秒）、shot、entity、tau（固有时）、a（带符号无量纲自旋）、X、F 和 camera。X 使用入射坐标 $[T,r,\theta,\psi]$，角度为弧度。设 $\Delta=r^2-2r+a^2$，与 Boyer–Lindquist 坐标的关系为

$$
dT=dt+\frac{2r}{\Delta}dr,\qquad d\psi=d\phi+\frac{a}{\Delta}dr.
$$

F 每行是一个逆变基矢的四个分量。F[0] 即四速度，X[0] 即坐标时间，不额外存储这两项。标架满足 $FgF^\mathsf{T}=\mathrm{diag}(-1,1,1,1)$。tetradError 返回最大元素绝对残差。序列校验阈值为 $10^{-8}$。

## M02 · 时空与运动

- metric(a,X) 返回协变度规。a=0 给出 Schwarzschild 极限。observer(a,r,theta,psi,v) 在零角动量观察者（ZAMO）标架中施加局域速度 v，返回 {a,X,F}。速度按径向外、极角增加、方位角增加排列，以 c 为单位。
- geodesic(event,times) 从给定初态按非负、不递减的固有时偏移采样。使用分离的 Kerr 方程，以 $\Sigma=r^2+a^2\cos^2\theta$ 将 Mino 时间导数转换为固有时导数。每步计算一个整步和两个半步 RK4，以差值的 $1/15$ 做外推。积分在每个目标时刻落点，方位角连续展开。每次调用上限一百万步。
- invariants(event,U,k) 返回 E、L、Q、K，类时取 k=1，零测地线取 k=0。traceRay(event,direction,options) 回溯一条光线。默认 step=0.035、limit=6000、source=100、cut=0.0005、maxTime=2000。须检查 status，步数或时间耗尽不代表逃逸。points 中 tau 为仿射参数，phi 是折回主值的入射方位角。error 是实验室的约束残差，不能当成全局位置误差。
- 当前观察者限制为 $|a|\le0.998$，$r>r_++10^{-8}$，极角与两极距离大于 $10^{-8}$ 弧度。静止实体须在静止极限面外。轴附近、长时间不稳定轨道和极端洛伦兹因子需单独检查收敛性。

## M03 · 摄影机

空间标架在每个事件由当地 ZAMO 纯 boost 重建，不做沿轨道的平行输运。恒等姿态的镜头随局域径向变化，无法直接表示陀螺仪锁定。主动单位四元数 orientation 按 [x,y,z,w] 排列，在局域空间基中旋转默认镜头。默认前向为负径向，上为负极角方向，右为正方位角方向。

图像左上角像素中心为 (0,0)，支持亚像素采样。fovYDeg 是垂直视场角（度），像素为正方形。pixelDirection 给出局域单位方向，projectDirection 逆投影，后半球返回 null。pixelRay 给出过去向光线切矢量，满足

$$
k^\mu=-F_0^\mu+\sum_{i=1}^3 d_i F_i^\mu,\qquad k\cdot k=0,\quad k\cdot F_0=1.
$$

~~~js
import {readFileSync} from 'node:fs'
import {decodeSequence,pixelDirection,traceRay} from './src/index.js'
const seq = decodeSequence(readFileSync('output/flyby.json','utf8'))
const f = seq.frames[38]
const d = pixelDirection(f.camera,959.5,539.5)
const ray = traceRay(f,d)
console.log(ray.status,ray.error)
~~~

## M04 · 场景与剪辑

按 examples/flyby.json 修改参数，调用 compileScene(scene)。同一场景共享 a、massSolar、fps。实体 id 和镜头 id 各自唯一。

| 字段 | 语义 |
|---|---|
| entities[].motion | geodesic 需要初始 X、velocity。static 固定三个空间坐标，只给 X |
| shots[].entity | 所绑定的实体 id，相机与该实体共点、共速 |
| count、tauStart、rate | 镜头帧数、起始固有时偏移、每秒影片对应的固有秒数 |
| width、height、keys | 画幅及完整关键帧列表。at 为镜头内帧号，从 0 开始严格递增 |
| orientation、fovYDeg | 短弧 SLERP、线性插值 |
| exposureEV、shutterFraction | 曝光补偿与快门占帧比例，线性插值，仅传递元数据 |

镜头内第 $i$ 帧采样于 $\tau_i=\mathrm{tauStart}+i\,\mathrm{rate}/(\mathrm{fps}\,t_M)$。最后一个关键帧之后保持参数。shots 按数组顺序硬切，整片 filmTime 连续。不同镜头可以回看同一事件，同一实体的请求会排序去重后统一积分。切换实体时需指定该实体的 tauStart，当前没有自动求解不同世界线的同时性，也没有计算其他实体的延迟像。

## 验证

test/ 下覆盖 Schwarzschild 圆轨道和径向下落、Kerr 正反向圆轨道一周、倾斜轨道守恒、光线终止、标架、投影、镜头插值、多实体剪辑、异常输入和 JSON 往返。Kerr 圆轨道使用[解析角速度](https://www.roma1.infn.it/teongrav/onde19_20/geodetiche_Kerr.pdf)作为独立对照。示例的最小采样半径约为 $10.11795M$（第 38 帧，从零计），仅代表离散采样值。
