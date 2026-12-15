# 三秒舱内小样

- 镜头资产：前缀版本 `f35a08b` 中的 `assets/spacecraft/observation_window.blend`。
- 使用 `engines/kerr/examples/inclined.json` 的第 24–95 帧，首尾均含，24 fps，480×270。第 24 帧是视频首帧，不是黑洞世界线的起点。
- CPU 路径生成背景和每帧 HDR 环境光；Cycles 渲前景。关闭吸积盘，空间采样等级 2，单快门时刻，16 个 Cycles 样本。适合测试，不是最终采样质量。
- Python 依赖锁定于 `pipelines/hybrid/requirements-preview.txt`。平台间 Blender 可执行文件不共享，要各自设置路径。云端测试：Node 24.24.0、Python 3.12.16、Blender 4.3.2（此构建无 OIDN）；Windows 原项目为 Blender 4.5.17，可传该版路径。本次未在 Windows 实际运行，不主张跨版本逐像素相同。
- `skyTint`、`skyBand` 暂时仅支持 CPU。最终本机 GPU 渲染前，应让 OpenCL 后端也实现相同的远景光源参数，再做 CPU/GPU 帧对照；不能简单开启 `--gpu` 就得到同一镜头。

## Linux

```sh
python -m pip install -r pipelines/hybrid/requirements-preview.txt
export OPENCV_IO_ENABLE_OPENEXR=1
export RCR_BLENDER=/usr/bin/blender
node --test tests/engines/kerr/*.test.js
python tests/pipelines/test_hybrid.py
python pipelines/hybrid/probe.py "$RCR_BLENDER"
node engines/kerr/cli/cli.js engines/kerr/examples/inclined.json output/inclined.json
python pipelines/hybrid/hybrid.py output/inclined.json engines/kerr/examples/observation_3s.json output/observation-3s 24 95 --blender "$RCR_BLENDER" --workers 5
python pipelines/hybrid/check_observation_clip.py output/observation-3s 24 95
python pipelines/hybrid/format_observation_preview.py output/observation-3s engines/kerr/examples/observation_3s.json output/observation-clean 24 95
ffmpeg -framerate 24 -start_number 24 -i output/observation-clean/%04d.png -frames:v 72 -c:v libx264 -crf 17 -pix_fmt yuv420p -movflags +faststart observation.mp4
```

## Windows PowerShell

```powershell
python -m pip install -r pipelines/hybrid/requirements-preview.txt
$env:OPENCV_IO_ENABLE_OPENEXR = "1"
$env:RCR_BLENDER = (Resolve-Path .\runtime\blender-4.5.17-windows-x64\blender.exe).Path
node --test tests/engines/kerr/*.test.js
python tests/pipelines/test_hybrid.py
python pipelines/hybrid/probe.py $env:RCR_BLENDER
node engines/kerr/cli/cli.js engines/kerr/examples/inclined.json output/inclined.json
python pipelines/hybrid/hybrid.py output/inclined.json engines/kerr/examples/observation_3s.json output/observation-3s 24 95 --blender $env:RCR_BLENDER --workers 5
python pipelines/hybrid/check_observation_clip.py output/observation-3s 24 95
python pipelines/hybrid/format_observation_preview.py output/observation-3s engines/kerr/examples/observation_3s.json output/observation-clean 24 95
ffmpeg -framerate 24 -start_number 24 -i 'output/observation-clean/%04d.png' -frames:v 72 -c:v libx264 -crf 17 -pix_fmt yuv420p -movflags +faststart observation.mp4
```

若使用其他 Blender 安装路径，修改变量即可。预览配置关闭 Cycles 降噪，仅为了兼容云端 Blender。展示版对不透明舱内做轻度单帧空间降噪，保留玻璃和原始窗外 EXR；没有跨帧混合。度量脚本检查线性合成、未解光线、黑洞阴影追踪和光弧总亮度稳定性；这不能证明每颗细星都无闪烁。
