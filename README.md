# RCR · 相对论电影渲染引擎 0.4

日常开发与部署统一使用 `main`。20 秒飞掠、45 秒球形舷窗和 V2 虫洞静帧共享这一个仓库，渲染入口与依赖保持独立。

## V2 · 旋转虫洞静帧

V2 新增独立的虫洞光线追迹、双侧天球、合成星云和相机成像模块，不改变原有 Kerr 黑洞流水线。当前验收范围是 CPU 静帧：无星云星空、暖色发射星云、冷色散射星云和旋转虫洞。默认星场是可复现的合成数据，不是 Gaia 实测星表；本阶段不生成视频，也未验收 GPU。

在仓库根目录使用 Python 3.12（Windows 可将 `python` 替换为 `py -3.12`）：

```powershell
python -m pip install -r rcr_v2/requirements.txt
python -m rcr_v2.render --scene all --width 512 --height 288 --samples 3 --refine 5 --hfov 102 --yaw 2.0 --output output/v2-stills --diagnostics
python -m rcr_v2.render --scene nebula --side -1 --width 512 --height 288 --output output/v2-cool
python -m unittest discover -s tests -p 'test_rcr_v2_*.py' -v
```

详见 [V2 使用手册](docs/v2/README.md)、[验收清单](docs/v2/VALIDATION_CHECKLIST.md)和[调研出处](docs/research/README.md)。论文 PDF、第三方仓库副本、星表和渲染输出不纳入 Git。

## 已有 Kerr 黑洞渲染

**45 秒《越过视界》：** [第二阶段运行手册](docs/phase02/spherical_production.md) 提供跨视界自由落体、前窗和侧窗、真实状态 HUD、角度检查、Slurm 与音视频验收命令。快速检查：`python -m beyond.render --mode single --profile smoke --frame 312 --output output/horizon-smoke`。

**20 秒短片《掠过黑洞》：** 在交我算运行 960×540、24 fps 的端到端测试，请从 [Slurm 部署指南](hpc/DEPLOY.md) 开始。指南含 Git LFS、Linux 环境、单帧／代表性帧／全片命令及可续跑步骤。下文的 6 秒示例仍可用于独立验证基础引擎。

RCR 用 JSON 描述 Kerr 黑洞附近的摄影机运动和镜头剪辑。给定黑洞自旋、摄影机初始位置与速度，`cli.js` 计算逐帧轨迹和局域标架，`render.js` 从每个像素回溯光线，生成黑洞阴影、薄吸积盘和背景星空。需要观测舱前景时，可用 Blender Cycles 渲染并合成。

## 用 CPU 渲染第一张图

在项目根目录运行以下命令。只需 Node.js 22.2 或更高版本，无需安装 npm 包、Python 或 Blender。

~~~powershell
node --version
node --test
node cli.js examples/flyby.json output/quickstart/flyby.json
node render.js output/quickstart/flyby.json output/quickstart examples/preview.json 38
~~~

打开 `output/quickstart/0038.png` 查看 320 × 180 的预览图。这个示例以 24 fps 飞掠黑洞，时长 6 秒，共 144 帧。帧号从 0 开始，第 38 帧是采样半径最小的一帧。

- `flyby.json` 保存全部 144 帧的摄影机数据。只调整渲染质量时可以复用它。
- `stats-38-38.json` 记录光线采样和终止统计。检查 `totals.error` 是否为 0。
- 最后一个参数指定帧号。将 `38` 改成 `36 40` 会输出第 36 至 40 帧，包括两端。重复运行会覆盖同名文件。

## 修改镜头

在 [flyby.json](examples/flyby.json) 或 [inclined.json](examples/inclined.json) 中调整轨道、镜头和关键帧。例如，把 `shots[0].keys[0].fovYDeg` 从 70 调到 45 可缩小飞掠镜头起始时的垂直视场。改动场景后，重新运行 `cli.js` 和 `render.js`。

[preview.json](examples/preview.json) 和 [still.json](examples/still.json) 控制输出宽度、吸积盘、积分步长和采样质量。将 `linear` 设为 `true` 会额外写出线性 HDR 图像（PFM）。

## 常用命令

| 命令 | 用途与输出 |
|---|---|
| `npm test` | 运行 Node.js 测试 |
| `npm run demo` | 编译飞掠镜头，写入 `output/flyby.json` |
| `npm run still` | CPU 渲染倾斜轨道第 48 帧，生成 `output/still/0048.png` 和 `0048.pfm`（1280 × 720） |
| `npm run gpu:test` | 检查 OpenCL 数值结果 |
| `npm run gpu` | 双精度渲染 1080p 静帧，写入 `output/hd-fp64/` |
| `npm run gpu:preview` | 单精度渲染 144 帧 PNG，写入 `output/full-fp32/` |
| `npm run verify` | 运行 Node.js 和混合渲染测试，校准环境贴图方向 |
| `npm run hero` | 生成 `output/hero/0048.png` 和可编辑的前景场景 `output/hero/0048/observation.blend` |
| `npm run hybrid` | 合成 6 秒视频 `output/hybrid/clip-0-143.mp4` |

### 可选渲染环境

- [CPU 成像与验证](STAGE3.md) 介绍光束采样、辐射模型与画质检查。
- [GPU 手册](GPU.md) 列出 OpenCL 依赖安装命令、设备选择和精度对照。需要支持 OpenCL 的驱动、Python、NumPy、OpenCV 及 [GPU 依赖](tools/requirements-gpu.txt)。
- [混合渲染手册](STAGE4.md) 介绍 Cycles、按帧缓存和视频核验。需要 Python、NumPy、支持 OpenEXR 的 OpenCV 和 Blender。脚本默认查找 `runtime/blender-4.5.17-windows-x64/blender.exe`。使用其他位置的 Blender 时，可直接调用 `tools/hybrid.py` 并传入 `--blender` 指定可执行文件路径。

## 仓库与资产

源码在 [src/](src/)，测试在 [test/](test/) 和 [tools/](tools/)，镜头与渲染配置在 [examples/](examples/)。[src/vendor/kerr.js](src/vendor/kerr.js) 改编自 General Relativity Laboratory 的 `kerr.js`，文件头保留原件 SHA-256。RK4 支持传入固有时导数函数。

Git 忽略 `runtime/` 和 `output/`。新克隆的仓库不包含 Blender、运行缓存或渲染序列。需要保留手工修改的场景时，将它另存到这两个目录之外，例如 `assets/observation.blend`。仓库已为 `*.blend` 配置 Git LFS，处理这些资产前请在本机安装 Git LFS 并运行 `git lfs install`。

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
const seq = decodeSequence(readFileSync('output/quickstart/flyby.json','utf8'))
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
| exposureEV、shutterFraction | 两者均线性插值。CPU 渲染时，曝光补偿影响显示亮度，快门占帧比例决定多次时间采样的范围 |

镜头内第 $i$ 帧采样于 $\tau_i=\mathrm{tauStart}+i\,\mathrm{rate}/(\mathrm{fps}\,t_M)$。最后一个关键帧之后保持参数。shots 按数组顺序硬切，整片 filmTime 连续。不同镜头可以回看同一事件，同一实体的请求会排序去重后统一积分。切换实体时需指定该实体的 tauStart，当前没有自动求解不同世界线的同时性，也没有计算其他实体的延迟像。

## 验证

test/ 下覆盖 Schwarzschild 圆轨道和径向下落、Kerr 正反向圆轨道一周、倾斜轨道守恒、光线终止、标架、投影、镜头插值、多实体剪辑、异常输入和 JSON 往返。Kerr 圆轨道使用[解析角速度](https://www.roma1.infn.it/teongrav/onde19_20/geodetiche_Kerr.pdf)作为独立对照。示例的最小采样半径约为 $10.11795M$（第 38 帧，从零计），仅代表离散采样值。
