# 本地环境

在仓库根目录使用 Python 3.11+。虫洞依赖见 [requirements](../../engines/wormhole/requirements.txt)，影片合成使用[飞掠环境](../../productions/flyby/requirements.txt)。固定版本不同，建议分环境安装，使用 --executable 指向对应解释器。Kerr 需要 Node.js ≥22.2。完整影片还需要 FFmpeg、ffprobe、Blender 及字体。使用 RCR_BLENDER 指定 Blender，FFmpeg 工具加入 PATH。跨视界 OpenCL 多设备环境用 RCR_CL_MATCH 指定设备。
