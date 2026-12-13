# 给 Codex 的提示词：《掠过黑洞》

以下可整段贴给 Codex，并附上解压后的 **RCR_双镜头复现包**。

---

帮我在 Windows 上复现并调整《掠过黑洞》。原项目在 `C:\Users\grzm2\Documents\RCR`，里面可能有我正在编辑的文件。请在解压后的独立复现目录工作，不覆盖原项目、不推送 GitHub、不安装全局依赖。样片是 20 秒、24 fps：1.75 秒片头，7 秒飞船外景，10 秒舱内，1.25 秒片尾。飞船动画是为构图设计的，不是相对论迟滞像求解。

## 先验证环境和画面

1. 核对 Node.js ≥22.2、Python 3.12 或 3.13。建立单独的 Python 虚拟环境，用里面的 Python 运行 `python -m pip install -r tools/short/requirements.txt`。
2. 查找实际的 Blender 可执行文件。可以先核对本机原项目下 `runtime\blender-4.5.17-windows-x64\blender.exe` 是否存在，或者使用已安装版本。把确认的路径赋给 PowerShell 的 `$env:RCR_BLENDER`，并核对 FFmpeg 能运行。不要写死云端的 `/usr/bin/blender`。FFmpeg 不在 PATH 时，传 `--ffmpeg "实际路径"`。
3. 设置 `$env:OPENCV_IO_ENABLE_OPENEXR = "1"`，运行 `node --test`、`python tools/test_hybrid.py` 和 `python tools/probe.py $env:RCR_BLENDER`。
4. 先跑 `python tools/short/run.py --mode scout --output output/flyby-scout`，打开 `output/flyby-scout/scout.png`。每个镜头取 5 帧，先看暗影是否出框、蓝弧是否从一侧移到另一侧。每次调参换一个新的 `output/` 子目录，避免用旧帧冒充新结果。

## 渲染整段

核对 Windows 字体路径，找不到就替换成已安装的中文衬线和黑体。先检查片头中文字是否正常。Windows PowerShell 示例：

```powershell
python tools/short/run.py --mode full --output output/flyby-preview --blender "$env:RCR_BLENDER" --width 640 --jobs 6 --threads 6 --font-serif "C:\Windows\Fonts\simsun.ttc" --font-sans "C:\Windows\Fonts\msyh.ttc" --font-index 0 --score "assets/audio/Decoherence_Flyby_20s.wav"
```

主产物是 `output/flyby-preview/flyby_preview.mp4`。去掉 `--score` 可生成无声版。窗外背景由 RCR 每帧重新追迹。舱内相机相对窗框固定，默认每 12 帧用 Blender 实渲一次 HDR 照明，间隔帧仅在线性空间插值舱内光照，保留全分辨率窗框遮挡边缘；不能用这套固定遮挡边缘处理新增的舱内推拉镜头。

## 一次只调一类参数

| 想改什么 | 调整哪里 |
| --- | --- |
| 舱内扫光快慢 | `--cabin-rate 28000`。先比较 25000 与 30000 的 scout。它改变每秒影片经过的固有时间，不改 24 fps。 |
| 外景运动快慢 | `--exterior-rate 11500`；飞船掠过的位置、时机、尺度单独在 `tools/short/flyby_ship.py` 里调。 |
| 蓝弧位置、颜色和宽度 | `examples/observation_window.json` 的 `skyBand.normal`（三维单位向量）、`width`、`radiance` 和 `skyTint`。保持天空和照明两路一致，不要贴屏幕光圈。 |
| 视角与轨迹 | `tools/short/plan.mjs` 的初始位置、速度、相机视场与方向。改完先检查轨迹和构图。 |
| 光弧或细星闪烁 | 先试 `--ray-step 0.085 --ray-level 2`；读 `meta.json` 的未求解统计，不要用泛光掩盖坏像素。 |
| 舱内噪点与过渡 | 分别试 `--light-samples 32`、`--light-stride 6` 或 `--light-width 448`，不要一次全加。 |
| 分辨率、曝光 | `--width 960`（宽度必须是 32 的倍数）。`--exposure-cabin`、`--exposure-exterior`、`--bloom` 是后期参数。 |

先检查飞船剪影、切镜头后的光照方向，以及窗框有没有明显跳闪。用 `ffprobe` 确认 480 帧、24 fps、20 秒，并逐帧解码验证；如实汇报用到的参数和未验证的部分。不要提交输出帧、缓存或软件安装目录。当前蓝色发光带只实现于 CPU 路径；如果要用我电脑的 RTX 5060 做终渲，先移植这一层到 OpenCL，并做同帧 CPU/GPU 对照，不要直接给现有命令加 `--gpu`。

配乐保留时，公开发布也请保留署名：《Decoherence》，Scott Buckley，CC BY 4.0，https://www.scottbuckley.com.au/library/decoherence/ 。本片使用节选，调整了响度与淡入淡出。
