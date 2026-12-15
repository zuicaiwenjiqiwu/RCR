# 在交我算部署 RCR

目标为 Rocky Linux 8.10、x86-64、glibc 2.28、CPython 3.11.7。安装一次即可供多个作业复用。项目应放在登录节点和计算节点都能以相同绝对路径访问、允许执行程序的共享目录。请在项目根目录执行命令，避免多个进程同时安装或在作业运行期间更新环境。

## 登录节点可以联网

用集群的 `module avail` 查找并加载提供 Python 3.11 的模块。模块名随分区和软件栈变化。下文假设加载后命令为 `python3`，且包含 `venv` 和 `ensurepip`。系统还需 Bash、GNU coreutils、awk、grep、tar、xz，联网下载端需 curl。

```bash
uname -sm
getconf GNU_LIBC_VERSION
python3 -c 'import sys, ensurepip, venv; print(sys.executable, sys.version)'
PYTHON="$(command -v python3)" bash deploy/slurm/common/bootstrap.sh
source runtime/env.sh
```

脚本在 `runtime/` 下解包二进制和字体，在 `.venv/` 中按 `productions/flyby/requirements.txt` 安装依赖，全程无需 root。默认解释器命令是 `python3.11`。脚本只做启动和小样本检查，完整渲染请在计算节点运行。

## 集群无法联网

在联网机器的项目根目录执行以下命令。Windows 可使用 Git Bash，无需在下载机安装 Python。只下载并验证文件，不会运行 Linux 二进制。

```bash
bash deploy/slurm/common/bootstrap.sh --download-only
tar -cf rcr-downloads.tar -C runtime downloads
```

将项目和 `rcr-downloads.tar` 分别传至集群。缓存通常被 Git 忽略，需单独传输。集群加载 Python 模块后执行

```bash
mkdir -p runtime
tar -xf rcr-downloads.tar -C runtime
PYTHON="$(command -v python3)" bash deploy/slurm/common/bootstrap.sh --offline
source runtime/env.sh
```

也可通过 `RCR_CACHE=/共享目录/downloads` 指向已解包缓存。离线模式逐个校验 SHA-256，缺失或损坏时报告文件路径。pip 始终使用 `--no-index`。保留整个缓存和校验清单可复用相同 FFmpeg 构建。更改 Python 依赖版本时同步更新脚本中的 wheel 链接和摘要。

## 作业环境

每个新 Bash 会话及作业都需加载安装时相同的 Python 模块，进入项目根目录并执行 `source runtime/env.sh`。该文件含绝对路径，会设置 `VIRTUAL_ENV`、`PATH`、`RCR_BLENDER`、`RCR_FONT_SERIF`、`RCR_FONT_SANS`、`RCR_FONT_INDEX=0`、`PYTHONNOUSERSITE=1`，并清除 `PYTHONHOME` 和 `PYTHONPATH`。搬迁项目时在新路径用缓存重新创建虚拟环境并运行安装脚本，避免复制旧虚拟环境。

```bash
source runtime/env.sh
command -v node python ffmpeg ffprobe
node -v
"$RCR_BLENDER" --version
python -c 'import cv2,numpy,PIL; print(cv2.__version__,numpy.__version__,PIL.__version__)'
ffmpeg -hide_banner -encoders | grep libx264
```

安装脚本在写入最终的 `runtime/env.sh` 前启动后台 Blender、导入 Python 库、用 Pillow 打开两款字体，并用 libx264 编码一帧交给 ffprobe 验证。若 Blender 提示动态库缺失，执行 `ldd runtime/blender-4.5.17-linux-x64/blender | grep 'not found'`，根据库名加载集群提供的图形运行库模块，或请管理员提供相应运行库。后台模式仍可能依赖系统图形库。启动成功仅说明依赖可用，GPU 后端需在分配的计算节点另行验证。

## 下载来源与版本

- [Node.js 22.24.0 官方清单](https://nodejs.org/dist/v22.24.0/SHASUMS256.txt)和 [Blender 4.5.17 官方清单](https://download.blender.org/release/Blender4.5/blender-4.5.17.sha256)提供 Linux x64 压缩包摘要。Blender 使用官方通用版加 `-b` 后台运行。
- [FFmpeg-Builds](https://github.com/FFmpeg-Builds/FFmpeg-Builds) 提供第三方 Linux x64 GPL 构建，目标平台为 glibc 2.28、Linux 4.18 及以上。首次下载选取 [8.1 分支的滚动构建及校验清单](https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/latest)。若发布切换导致摘要不匹配，重新运行联网下载。脚本按摘要区分安装目录。
- [Noto CJK](https://github.com/notofonts/noto-cjk/tree/f8d157532fbfaeda587e826d4cd5b21a49186f7c) 使用简体中文 Serif 和 Sans Regular 独立 OTF，许可随字体保存。字宽和 Windows 宋体、微软雅黑有差异，成片前检查字幕换行和边缘。
- PyPI 的 [NumPy 2.2.6](https://pypi.org/project/numpy/2.2.6/#files)、[opencv-python-headless 4.12.0.88](https://pypi.org/project/opencv-python-headless/4.12.0.88/#files)、[Pillow 11.3.0](https://pypi.org/project/pillow/11.3.0/#files) 均使用 Linux x86-64 manylinux2014 wheel。脚本固定这三份文件的 SHA-256。
