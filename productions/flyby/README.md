# RCR 双镜头样片

从仓库根目录执行 `python -m rcr produce flyby --config productions/flyby/configs/preview.json`，或参照[本地调参指南](../../docs/guides/Codex_启动渲染与调参.md)。默认使用跨平台 CPU 光线追迹。外景飞船场景可直接在 Blender 打开，舷窗资产用原有的 `RCR_Foreground` 集合。交付样片使用 640×360、24 fps、20 秒，飞船透明前景原始画幅 480×270。两镜头以同一个冷蓝远景光源配色。背景逐帧计算；只有固定舱内的 21 个 HDR 照明关键帧之间使用线性插值。两镜头的剪辑时间不是物理固有时间。

云端样片的外景选择了可复核的 EGL/GLSL FP32 原型（`external.frag` 与 `egl_external.py`），主要方程与 RCR 光线追迹相同。它在 Linux 的 Mesa 上跑了固定四点空间采样。Windows 的标准启动命令仍调用 CPU 自适应版本；两者构图和光源一致，但细星及临界边缘不主张逐像素一致。本次未在 Windows 或 RTX 的 OpenCL 渲染链上运行新镜头。

配乐取自 Scott Buckley 的《Decoherence》（CC BY 4.0）。片尾和 MP4 元数据包含署名；对外发布仍应在描述中保留署名，见 `assets/audio/CREDITS.txt`。

## 交我算 20 秒联调

测试入口 `productions/flyby/cluster.py`，配置 `deploy/slurm/flyby/test960.json`，部署见 [交我算环境](../../deploy/slurm/common/ENVIRONMENT.md)。该流程使用跟踪的 `assets/spacecraft/flyby_ship.blend`（含动画、程序材质和灯光）和 `assets/spacecraft/observation_window.blend` 的 `RCR_Foreground` 集合。Kerr 背景和照明环境图由 Node CPU 计算；`RCR_DEVICE=CUDA` 或 `OPTIX` 只改变 Blender Cycles 的设备，不改变背景后端。

`single --frame N` 使用全片从 0 开始的帧号，`proof` 输出第 20、150、330、465 帧（标题、外景、舱内、片尾各一帧），`full` 合成 480 帧并核验 960×540、24 FPS、20 秒及配乐。截点依次为 0、42、210、450，共四段。舱内非照明关键帧（如 331）会按相邻两帧的线性照明结果合成，窗外仍独立追迹。

重复使用同一个 `--output` 可以续渲。已校验的中间层和画面以 SHA-256 记录在 `verified.json`；损坏或未校验的文件重算。配置、源文件、字体或设备改变时，使用新的输出目录。CPU 线程和光追工作进程数可在续渲时随 Slurm 资源调整。预留至少 4 GB 输出空间；测试渲染及中间层都不属于源资产。
