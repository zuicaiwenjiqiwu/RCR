# 《彼岸》冷蓝版

25 秒，24 fps，600 帧。来自 RCR-cold-blue-25s-1080p.zip，SHA256 为 `3143ddc1bafc3ce182feba6a2cfeb209e33ef8ecf9a2cc93d53f91215ed72372`。包内七个基础文件与迁移前虫洞引擎一致。保留[相机姿态](configs/camera-poses.json)、星表索引、轨迹检查记录和原始音画资产。姿态依据预演重建，帧 0 和 432 是已知锚点，帧 336 过喉。轨迹用于构图，原始逐帧轨迹未找回。历史长喉时间轴和编码脚本独立保留，不参与本片。

从仓库根目录运行，依赖见[虫洞环境](../../engines/wormhole/requirements.txt)。

```sh
python -m rcr produce cold_blue --config productions/cold_blue/configs/preview.json
python -m productions.cold_blue.rendering.cold_hpc --poses productions/cold_blue/configs/camera-poses.json --out output/cold-frames --validate-only
```

预览直接追迹两个锚点。历史比较工具 cold.py 需要另备 runtime/ref.rgb，常规渲染不依赖该文件。Linux 集群使用 [Slurm 指南](../../docs/deployment/README.md)。完整作业使用 16 核 CPU，编码需 FFmpeg 和 ffprobe，输出在 output/productions/cold_blue/slurm。输入变化请换新目录，避免并发写同一个帧目录。原包未提供音轨作者和许可说明，保留原始 AAC 文件及来源记录。

完整平台任务使用 configs/full.json，固定 1920×1080。将预览命令中的 preview.json 替换为 full.json 即会启动全片渲染，请按实际计算资源安排。支持原配置配合 --resume 指向原运行目录。

轨迹验收命令为 `python -m productions.cold_blue.validation.check_track --output output/cold-track-check`，按 96×54 追踪全部 600 个姿态。
