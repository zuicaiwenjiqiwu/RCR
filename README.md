# RCR 3.0 · 物理模拟与可视化

[Pyro 三维浮力火焰](engines/pyro/README.md) · [单瓣展开与火焰对照实验](docs/research/fire_lotus/E01_E02.md)

平台负责调度、记录和复现。引擎各自定义物理量、数值方法和科学数据，影片项目组合引擎与制作流程。
从仓库根目录使用 Python 3.11+。仅查询清单无需安装科学计算包。虫洞建议 Python 3.12，Kerr 需要 Node.js 22.2+。各引擎的依赖可装在独立环境中。

```sh
python -m rcr list
python -m rcr info wormhole
python -m pip install -r engines/wormhole/requirements.txt
python -m rcr run wormhole render --config experiments/wormhole/baseline/preview.json
python -m rcr run kerr render --config experiments/kerr/preview.json
python -m rcr run kerr_infall probe --config experiments/kerr_infall/probe.json
python -m rcr produce flyby --config productions/flyby/configs/preview.json
python -m rcr produce beyond_the_horizon --config productions/beyond_the_horizon/configs/preview.json
python -m rcr produce cold_blue --config productions/cold_blue/configs/preview.json
```

命令打印本次运行目录。打开其中的 `results/` 查看图像或数据，失败时查 `logs/stderr.log`。
加 `--dry-run` 查看生效配置和命令，加 `--set observer.l=2.5` 改变虫洞观察距离。跨视界默认输出物理 EXR，设置好 RCR_BLENDER 后可加 `--set stage=all` 生成舱景。

[任务协议](docs/architecture/README.md) · [物理约定](docs/physics/README.md) · [智能体规范](AGENTS.md) · [开发与测试](CONTRIBUTING.md) · [版本变更](CHANGELOG.md) · [部署](docs/deployment/README.md) · [迁移验收](docs/progress/restructure.md)

| 组件 | 说明 |
|---|---|
| [kerr](engines/kerr/README.md) | 黑洞外部轨道与吸积盘 |
| [binary_black_hole](engines/binary_black_hole/README.md) | 后牛顿与数值轨道匹配、半解析度规及光线诊断 |
| [kerr_infall](engines/kerr_infall/README.md) | 跨视界世界线与光场 |
| [wormhole](engines/wormhole/README.md) | 双侧天球及虫洞 |
| [flyby](productions/flyby/README.md) | 20 秒飞掠 |
| [beyond_the_horizon](productions/beyond_the_horizon/README.md) | 45 秒越过视界 |
| [cold_blue](productions/cold_blue/README.md) | 25 秒冷蓝《彼岸》 |
| [《时空的回响》](experiments/binary_black_hole/adm_sks_round6.md) | 40 秒双黑洞实验预演、RTX 关键帧与 Slurm 验收 |

## 直接使用模块

| 想做什么 | 从哪里开始 | 输入 → 输出 |
|---|---|---|
| 自定义 Kerr 轨道、镜头或吸积盘 | [场景编译](engines/kerr/cli/cli.js) · [CPU 渲染](engines/kerr/cli/render.js) | 场景 JSON → 帧序列 JSON → PNG、可选 PFM、采样统计 |
| 制作 20 秒《掠过黑洞》 | [本地预览](productions/flyby/run.py) · [集群生产](productions/flyby/cluster.py) | 外景和舱内两条序列 → 背景、照明、飞船与舷窗 → 480 帧成片 |
| 制作 45 秒《越过视界》 | [Beyond 渲染器](productions/beyond_the_horizon/render.py) · [球形罩部署](docs/architecture/horizon/spherical_production.md) | 世界线与视线配置 → 逐帧状态、透视和全景 EXR → 舱景、HUD、视频 |
| 研究虫洞成像或生成星空 | [V2 渲染器](engines/wormhole/rendering/cli.py) · [使用手册](docs/guides/wormhole/README.md) | 命令行参数、可选星表 → PNG、JSON 报告、可选 NPZ 数组 |

[快速上手](#快速上手) · [技术栈](#技术栈) · [Kerr 数据结构](#kerr-数据结构) · [飞掠短片](#飞掠短片) · [跨视界短片](#跨视界短片) · [虫洞静帧](#虫洞静帧) · [验证与资产](#验证与资产)

## 快速上手

在仓库根目录运行。基础 CPU 示例只需要 **Node.js ≥ 22.2**，使用内置模块，无需安装 npm 包。

```sh
node --version
node engines/kerr/cli/cli.js engines/kerr/examples/flyby.json output/quickstart/flyby.json
node engines/kerr/cli/render.js output/quickstart/flyby.json output/quickstart engines/kerr/examples/preview.json 38
```

| 生成文件（相对 `output/quickstart/`） | 打开后看什么 |
|---|---|
| `flyby.json` | 24 fps、6 秒、144 帧的相机序列。`frames[38].X[1]` 是本例离散采样的最小半径，约 $10.118M$ |
| `0038.png` | 320 × 180 的第 38 号帧，帧号从 0 开始 |
| `stats-38-38.json` | `stats["38"]` 记录单帧统计，`totals` 汇总整个区间。检查 `totals.error` 是否为 0 |

`engines/kerr/cli/render.js` 的末尾参数为 `[first [last]]`。省略时只渲染第 0 帧，写成 `36 40` 会渲染 5 帧，**包含两端**。同名文件会被覆盖。

- **改轨道或构图**时，编辑 [flyby.json](engines/kerr/examples/flyby.json) 并重新执行两条命令。例如把 `shots[0].keys[0].fovYDeg` 从 70 改为 45，开场视野会收窄。
- **改画质或吸积盘**时，编辑 [preview.json](engines/kerr/examples/preview.json)，复用已有序列，只重跑 `engines/kerr/cli/render.js`。可参考 [still.json](engines/kerr/examples/still.json) 开启线性 HDR 输出。

## 技术栈

| 层次 | 技术与职责 | 代码与依赖 |
|---|---|---|
| Kerr 基础引擎 | JavaScript ES Modules、Node.js Worker Threads。计算测地线、局域标架、像素光线、辐射与自适应采样 | [公共 API](engines/kerr/src/index.js) · [脚本与版本](package.json) · [CPU 成像](docs/archive/STAGE3.md) |
| Kerr GPU | Node.js 生成渲染计划，Python / PyOpenCL 调用 OpenCL C 内核。需要设备驱动 | [内核](engines/kerr/backends/opencl/) · [GPU 手册](docs/guides/GPU.md) · [OpenCL 依赖](engines/kerr/backends/opencl/requirements-gpu.txt) |
| 短片合成 | Blender Cycles 渲染前景，NumPy、支持 OpenEXR 的 OpenCV 和 Pillow 处理图层与字幕，FFmpeg 编码 | [混合渲染](docs/archive/STAGE4.md) · [短片依赖](productions/flyby/requirements.txt) · [舱体生成脚本](assets/spacecraft/) |
| Beyond 物理 | Python / NumPy 双精度参考实现，可选独立的 OpenCL 后端 | [物理模块](engines/kerr_infall/physics/) · [投影与加速](engines/kerr_infall/backends/) · [电影合成](productions/beyond_the_horizon/) |
| V2 静帧 | Python 3.12、NumPy、SciPy、Pillow。CPU 光线积分、天球采样与光学成像 | [engines/wormhole/](engines/wormhole/) · [V2 依赖](engines/wormhole/requirements.txt) |
| 集群运行 | Bash / Slurm，分批提交、校验与续渲 | [20 秒作业](deploy/slurm/flyby/DEPLOY.md) · [45 秒作业](docs/architecture/horizon/hpc.md) |

以下 Python 命令假定已激活相应虚拟环境。**短片与 V2 建议分开安装**，两份依赖清单固定了不同版本的 NumPy 和 Pillow。`engines/kerr/backends/opencl/requirements-gpu.txt` 仅补充 OpenCL 相关包。仅使用基础 Kerr GPU 渲染时，还需安装 [NumPy 和 OpenCV](pipelines/hybrid/requirements-preview.txt)。

## Kerr 数据结构

基础引擎将**摄影机在什么位置、看向哪里**和**如何采样画面**分开保存。两个输入文件都用 JSON，但只有场景文件需要编译。

```text
engines/kerr/examples/flyby.json                      engines/kerr/examples/preview.json
  rcr.scene/1                              渲染设置
       │ engines/kerr/cli/cli.js → compileScene()               │
       ▼                                       │
output/quickstart/flyby.json                   │
  rcr.sequence/1 ────► engines/kerr/cli/render.js ◄─────────────┘
                           │ renderFrame()
                           ├── 0038.png / 可选 0038.pfm
                           └── stats-38-38.json
```

### 1. 场景输入 `rcr.scene/1`

一个场景可以有多个运动实体和镜头。`shots[].entity` 引用 `entities[].id`，多个镜头可以跟随同一实体。镜头按数组顺序硬切，实体和镜头各自的 ID 必须唯一。实现见 [scene.js](engines/kerr/src/protocol/scene.js)，完整输入见 [倾斜轨道示例](engines/kerr/examples/inclined.json)。

| 字段 | 类型与约束 | 物理或剪辑含义 |
|---|---|---|
| `schema`、`a`、`massSolar`、`fps` | 固定版本串、三个数值，$\lvert a\rvert\le0.998$，质量尺度和帧率为正 | 全片共享带符号自旋、质量尺度和每秒帧数 |
| `entities[].X` | 长度 4 的数值数组 | 入射 Kerr 坐标 $[T,r,\theta,\psi]$，角度用弧度 |
| `entities[].motion`、`velocity` | `geodesic` 必填三维速度，`static` 必须省略速度 | 速度相对零角动量观察者（ZAMO），依次沿径向外、极角增加、方位角增加方向，模小于 1，以 $c$ 为单位 |
| `shots[].count`、`tauStart`、`rate` | 正整数、非负数、正数 | 帧数、起始固有时偏移（几何单位）、每秒影片对应的固有秒数 |
| `shots[].width`、`height` | 正整数 | 相机画幅，决定默认宽高比 |
| `shots[].keys[].at` | 镜头内整数帧号 | 首项为 0，严格递增且小于 `count`，末项之后保持最后姿态和参数 |
| `keys[].orientation` | 单位四元数 `[x,y,z,w]` | 在局域空间基中主动旋转，按短弧 SLERP 插值 |
| `keys[].fovYDeg`、`exposureEV`、`shutterFraction` | 垂直视场角 $(0,180)$ 度、曝光补偿、快门占帧比例 $[0,1]$ | 每个关键帧都要给全，三项线性插值 |

**时间换算。** 设全片帧号为 $n$，当前镜头内帧号为 $i$。`filmTime` 连续累加，`tau` 从当前镜头指定的固有时起算。同一实体重复请求的采样时刻会合并，切换实体时需自行指定各自的时钟。

$$
t_{\rm film}=\frac{n}{\mathrm{fps}},\qquad
\tau_i=\mathrm{tauStart}+\frac{i\,\mathrm{rate}}{\mathrm{fps}\,t_M}.
$$

引擎取 $G=M=c=1$。`massSolar` 给出中心天体引力参数与标称太阳引力参数的比值。[units()](engines/kerr/src/protocol/protocol.js) 返回的 `lengthM` 和 `timeS` 分别对应下式的 $\ell_M$（米）和 $t_M$（秒）。

$$
\mu=\mathrm{massSolar}\times1.3271244\times10^{20}\ \mathrm{m^3\,s^{-2}},\qquad
\ell_M=\mu/c^2,\qquad t_M=\mu/c^3.
$$

### 2. 编译结果 `rcr.sequence/1`

序列头保存 `schema`、`chart = "Kerr-ingoing-T-r-theta-psi"`、`signature = "-+++"`、`units = {massSolar, lengthM, timeS}`、`fps`。`frames` 数组长度等于所有镜头的 `count` 之和。

| `frames[n]` 内的字段 | 含义 |
|---|---|
| `frame`、`filmTime`、`shot`、`entity` | 全片索引、影片秒数、镜头 ID、实体 ID |
| `tau`、`a`、`X` | 实体固有时偏移、自旋、当前四坐标。`X[0]` 为坐标时间，与前两种时间分别存储 |
| `F` | $4\times4$ 数组，每行是一个逆变基矢，`F[0]` 是四速度，后三行是局域空间基 |
| `camera` | `width`、`height` 和插值后的 `orientation`、`fovYDeg`、`exposureEV`、`shutterFraction` |

[协议校验](engines/kerr/src/protocol/protocol.js)要求同一镜头内 `tau` 和 `X[0]` 严格递增，标架满足 $FgF^\mathsf{T}=\mathrm{diag}(-1,1,1,1)$，最大元素绝对残差小于 $10^{-8}$。跨语言读写请保留双精度可往返的有效数字，单位和影片时间按精确相等校验。

在根目录保存以下示例为 `inspect.mjs`，运行 `node inspect.mjs` 即可检查预览帧对应的中心光线。

```js
import { readFileSync } from 'node:fs'
import { decodeSequence, pixelDirection, traceRay } from './engines/kerr/src/index.js'

const seq = decodeSequence(readFileSync('output/quickstart/flyby.json', 'utf8'))
const f = seq.frames[38]
const { width, height } = f.camera
const d = pixelDirection(f.camera, (width - 1) / 2, (height - 1) / 2)
const ray = traceRay(f, d)
console.log(f.filmTime, f.tau, f.X[1], ray.status, ray.error)
```

[相机](engines/kerr/src/camera/camera.js)以左上像素中心为 $(0,0)$。默认前、上、右分别指向负径向、负极角和正方位角方向。[轨道求解器](engines/kerr/src/physics/physics.js)在每个事件由当地 ZAMO 重建标架，恒等姿态会跟随局域径向变化。该实现要求观察者位于外视界之外并避开极轴，静止实体还须位于静止极限面之外。`traceRay` 的 `error` 是约束残差，光线结局应读取 `status`。

### 3. 渲染设置与图像

[renderFrame()](engines/kerr/src/rendering/render.js) 读取 `width`，省略 `height` 时按相机宽高比取整。`disk` 控制吸积盘参数，`level` 控制空间采样，`temporal` 控制快门内时间采样，`step` 控制积分步长。

返回值中的 `hdr` 为线性 `Float32Array`，`rgb` 为显示用 `Uint8Array`，均按 RGB 交错排列，长度为 $3WH$。命令行将 `rgb` 写为 PNG，`linear: true` 时额外将 `hdr` 写为 PFM。统计中的 `sky`、`disk`、`shadow` 和 `error` 按光线样本计数，一个像素可以贡献多个样本。

## 飞掠短片

《掠过黑洞》沿用上述场景和序列格式。[plan.mjs](productions/flyby/timeline/plan.mjs) 从 `engines/kerr/examples/inclined.json` 派生 `external-scene.json` 和 `cabin-scene.json`，分别编译为 `external.json` 和 `cabin.json`。

```sh
python -m pip install -r productions/flyby/requirements.txt
python productions/flyby/run.py --mode scout --output output/flyby-scout
```

`scout` 无需 Blender，从两个镜头各抽取 5 帧拼成 `scout.png`。本地 `run.py` 要求使用 `output/` 下的新目录或空目录。制作完整短片可参考[本地运行与调参](docs/guides/Codex_启动渲染与调参.md)和[短片说明](productions/flyby/README.md)。

**全片帧号与镜头帧号**按 24 fps 换算。下表区间均包含两端。

| 全片帧号 | 片段 | 序列取值 |
|---|---|---|
| 0–41 | 片头 | 标题卡 |
| 42–209 | 外景 | `external.frames[n - 42]`，共 168 帧 |
| 210–449 | 舱内 | `cabin.frames[n - 210]`，共 240 帧 |
| 450–479 | 片尾 | 署名卡 |

[背景渲染脚本](productions/flyby/rendering/render_layers.mjs)按镜头内帧号写出 `meta.json` 和 `bg.rgb`。后者是无文件头的线性 RGB，可用 `np.fromfile(path, np.float32).reshape(height, width, 3)` 读取，尺寸取自同目录的元数据。舱内照明关键帧另有 `env.rgb`，中间帧插值照明，窗外背景仍逐帧追迹。

[集群入口](productions/flyby/cluster.py)读取 [test960.json](deploy/slurm/flyby/test960.json)，以 `verified.json` 校验和续渲，完整任务生成 `flyby_960.mp4` 与 `validation.json`。该路径的 Kerr 背景由 Node CPU 计算，`RCR_DEVICE` 选择的是 Cycles 设备。详见[交我算部署](deploy/slurm/flyby/DEPLOY.md)。

## 跨视界短片

《越过视界》使用独立的 `rcr.horizon.v1` 配置。[默认配置](productions/beyond_the_horizon/configs/production_config.json)使用联合视线关键帧，命令行默认舱型为 `three-port`。球形罩版本需要显式选择 [natural_gaze.json](productions/beyond_the_horizon/configs/natural_gaze.json) 和 `--cabin spherical`。

已安装上节短片依赖后，可用 CPU 检查自然转头时间轴与穿越帧。以下命令只运行规划和物理阶段，无需 Blender。

```sh
python -m productions.beyond_the_horizon.render --config productions/beyond_the_horizon/configs/natural_gaze.json --mode plan --profile smoke --output output/horizon-smoke
python -m productions.beyond_the_horizon.render --config productions/beyond_the_horizon/configs/natural_gaze.json --mode single --profile smoke --frame 312 --stage physics --output output/horizon-smoke
```

### 输入与时钟

- `worldline` 描述质量、自旋、起止半径、能量和轴向角动量。`rays` 给出积分参数，`accuracy` 按画质档位覆盖部分参数。当前配置要求 `accretion_disk: false`。
- `camera.hfov_deg` 是**水平**视场角。`camera.keyframes` 每项为 `[影片秒, 偏航角, 俯仰角]`。自然转头版改用 `tracks.yaw` 和 `tracks.pitch`，每项为 `[影片秒, 角度, 后续区间的时间偏置]`。两种写法互斥。
- `profiles` 决定分辨率、帧率和全景采样间隔。[时间轴](productions/beyond_the_horizon/timeline/__init__.py)将影片秒数映射到自由落体固有时。默认第 26 秒穿越外视界，在 `smoke` 的 12 fps 下为帧 312，在 `test` 和 `final` 的 24 fps 下为帧 624。`final` 全片共 1080 帧，1920 × 1080。
- `--mode full --start 36 --end 40` 处理帧 36 至 39，**不含结束帧**。

### 中间数据与复用

| 输出路径 | 内容与用途 |
|---|---|
| `production_config.json`、`timeline.json` | 前者保存生效配置、物理指纹和穿越帧号，后者由 `plan` 输出逐帧计划 |
| `states/NNNN.json` | `time_s` 为影片秒，`proper_time_M` 和 `proper_time_s` 为固有时的两种单位。`position` 使用笛卡尔 Kerr–Schild 坐标 $[T,x,y,z]$，`tetrad` 各行依次为四速度、右、上、前 |
| `perspective/`、`panorama/` | 线性浮点 EXR。透视图逐帧计算，全景图按 `anchor_stride` 选取锚帧，必要时插值 |
| `diagnostics/`、`metrics/` | 光线状态图、状态计数和逐帧耗时。`counts[4]` 为步数耗尽，`counts[5]` 为数值失败 |
| `cut/`、`physical_display/`、`panorama_display/` | 合成成片、物理视图和全景视图的 PNG 序列 |
| `composite_config.json`、`verified/` | 合成参数及逐帧文件摘要，供续渲和编码前校验 |

`states` 中的 `frequency_shift` 来自舱体后向参考光线 `[0,0,-1]`，未命中外部天球时为 `null`。该坐标系和标架顺序与 Node 的 `X`、`F` 不同，不能直接互换。

修改 HUD、舱型或调色时，可用 `--stage composite` 读取相同配置下的物理缓存。更换世界线、视线、画质档位、后端或精度时，使用新的 `--output` 子目录。完整序列通过校验后可用 `--mode encode` 编码。详见[接口规范](docs/architecture/horizon/interface_specification.md)、[物理验证](docs/architecture/horizon/physics_validation.md)和[球形罩生产手册](docs/architecture/horizon/spherical_production.md)。

## 虫洞静帧

V2 以喉部半径为长度单位，直接从命令行构建场景。当前验收范围为 CPU 静帧。请在独立的 Python 3.12 环境中运行。

```sh
python -m pip install -r engines/wormhole/requirements.txt
python -m engines.wormhole.rendering.cli --scene all --width 512 --height 288 --samples 3 --refine 5 --hfov 102 --yaw 2.0 --output output/v2-stills --diagnostics
python -m engines.wormhole.rendering.cli --scene nebula --side -1 --width 512 --height 288 --output output/v2-cool
```

`all` 生成 `stars.png`、`nebula.png` 和 `wormhole.png`。`--side` 只选择直接观察的天球，虫洞画面中每条光线的归属由[追迹器](engines/wormhole/physics/geodesics.py)求解。`--metric` 支持 `teo`（默认简化旋转模型）、`ellis` 和 `dneg`。采样数按每轴指定，上例普通像素取 $3^2=9$ 个样本，加密像素取 $5^2=25$ 个样本。

[天球模块](engines/wormhole/sky/environment.py)默认使用固定种子生成合成星场。`--catalog` 可为 $+1$ 侧读取本地 Gaia 兼容 CSV，列为 `source_id,ra,dec,phot_g_mean_mag,bp_rp`。ID 按唯一字符串保留，赤经赤纬用度，颜色缺失时使用代理值。

### 如何读取诊断结果

`report.json` 保存 `config` 和 `scenes`。检查 `scenes.wormhole.ray_status`、`coverage_fraction` 和 `g_range` 可了解光线结局、画面覆盖比例和频移范围。启用 `--diagnostics` 后，每个场景还会生成同名 NPZ。

| 数组 | 形状 | 含义 |
|---|---|---|
| `linear_hdr` | `(H, W, 3)` | 所有场景均有，成像与显示变换前的线性 RGB |
| `direction`、`universe`、`g`、`status` | 方向为 `(H, W, 3)`，其余为 `(H, W)` | 虫洞像素中心的方向、天球归属、频移因子和状态。状态 0 成功、1 困陷、2 未解 |
| `coverage` | `(H, W, 3)` | 子样本的面积占比，通道依次为 $-1$ 侧、$+1$ 侧、未成功解析 |
| `refined` | `(H, W)` | 标记加密采样像素的布尔掩码 |

分析虫洞边界时，`universe` 只代表中心光线，`coverage` 才能反映一个像素同时覆盖两侧天球的情况。更多细节见 [V2 验收清单](docs/guides/wormhole/VALIDATION_CHECKLIST.md)和[研究与方程索引](docs/research/README.md)。

## 验证与资产

测试集中在 tests/。按所用环境选择测试，完整指令见 [贡献指南](CONTRIBUTING.md)。

| 命令 | 检查范围 |
|---|---|
| `node --test tests/engines/kerr/*.test.js` | Kerr 轨道、标架、相机投影、协议往返、辐射与渲染 |
| `npm run gpu:test` | 基础引擎 OpenCL 数值测试 |
| `npm run verify` | Node 测试、混合渲染与 Cycles 环境贴图方向 |
| `python -m unittest discover -s tests -t . -p "test_horizon_*.py" -v` | 时间轴、物理、舱体、HUD 与合成流程 |
| `python -m unittest discover -s tests/deployment -t . -v` | 投影、集群适配与后端对照 |
| `python -m unittest discover -s tests -t . -p "test_wormhole_*.py" -v` | 虫洞测地线、光谱、图形与静帧集成 |

- 日常开发和部署使用 `main`。`output/` 和 `runtime/` 由 [Git 忽略](.gitignore)，分别存放生成结果和本地运行环境。需长期维护的资产放在 [assets/](assets/)。
- `*.blend` 由 [Git LFS](.gitattributes) 管理。使用飞船和舷窗资产前，在克隆目录执行 `git lfs install --local`、`git lfs pull` 和 `git lfs fsck`。
- [Kerr 数值代码](engines/kerr/vendor/kerr.js)改编自 General Relativity Laboratory 的 `kerr.js`，文件头保留原件 SHA-256。飞掠短片配乐为 Scott Buckley 的《Decoherence》，发布时保留[配乐署名](assets/audio/CREDITS.txt)。
