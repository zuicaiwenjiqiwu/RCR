# 《掠过黑洞》在交我算跑 20 秒测试片

这条路线用于验证端到端链路，不是 1080p 终渲：**960×540、24 fps、480 帧、20 秒**。片头／外景／舱内／片尾占 42／168／240／30 帧。保留 Kerr 光线追迹、蓝色发光带、关闭吸积盘、飞船掠过、舱内扫光和带署名的原配乐。

## 1. 取得完整工程

在能提交 `debuga100` 的登录节点进入计算节点也能访问的共享项目目录：

```bash
git lfs install
git clone --branch main https://github.com/zuicaiwenjiqiwu/RCR.git RCR-flyby
cd RCR-flyby
git lfs pull
git lfs fsck
git lfs ls-files
git log -1 --oneline
```

如果已有工作区，建议另克隆，不覆盖未提交的项目改动。两个 Blender 文件是 `assets/spacecraft/observation_window.blend` 和 `assets/spacecraft/flyby_ship.blend`，不是项目运行时或成片输出。舱体材料和飞船材质由 Blender 节点／脚本定义，无需外链图片纹理。音频、剪辑配置及脚本保留在仓库。不要提交 `runtime/`、`output/`、`.venv/`、`*.sif`、Slurm 日志和任何凭据。LFS 对象获取失败时先修复克隆，不要拿指针文本当资产。

## 2. 安装 Linux 无头运行环境

主要版本：Node.js 22.24.0、Blender 4.5.17 LTS、Python 3.11.x、NumPy 2.2.6、OpenCV 4.12.0.88、Pillow 11.3.0、含 libx264/AAC 的 FFmpeg、Noto CJK。FFmpeg 使用安装脚本记录的构建和摘要；需要复现时重用同一下载缓存。具体下载、校验、离线安装和 Apptainer 注意事项见 [ENVIRONMENT.md](../common/ENVIRONMENT.md)。

先加载平台上实际提供的 Python 3.11 模块，再执行：

```bash
PYTHON="$(command -v python3)" bash deploy/slurm/common/bootstrap.sh
source runtime/env.sh
node --test tests/engines/kerr/*.test.js
python tests/productions/test_cluster.py
python tests/pipelines/test_hybrid.py
```

环境文件在本机生成，不入 Git。Blender 通过实际的 `RCR_BLENDER` 路径以 `-b` 运行，不依赖 Windows 的 `.exe` 或 GUI。CUDA 的验证在分配了 MIG 的计算节点做，登录节点不跑整片。

## 3. Slurm：先单帧，再代表性帧，再全片

先以正在运行的分区限制为准：

```bash
sinfo -p debuga100 -o '%P %l %G'
source runtime/env.sh
RCR_DRY_RUN=1 RCR_DEVICE=CUDA RCR_OUTPUT=output/flyby-mig bash deploy/slurm/flyby/submit.sh single 330
RCR_DEVICE=CUDA RCR_OUTPUT=output/flyby-mig bash deploy/slurm/flyby/submit.sh single 330
```

默认申请一项 GPU 资源、单节点、`debug` QOS、最多两小时。以站点实际 GRES 名、时限和已分配资源为准，用 `RCR_GRES`、`RCR_TIME`、`RCR_CPUS` 覆盖。若此前的 OpenCL 作业还在跑，等它结束，不要在调试队列并发提交。CUDA 单帧失败时读日志；若是设备枚举或显存问题，先在新输出目录用 `RCR_DEVICE=CPU` 对照。不要在同一目录混入不同设备或参数的结果。

单帧成功后，依次提交并等上一项完成：

```bash
RCR_DEVICE=CUDA RCR_OUTPUT=output/flyby-mig bash deploy/slurm/flyby/submit.sh proof
RCR_DEVICE=CUDA RCR_OUTPUT=output/flyby-mig bash deploy/slurm/flyby/submit.sh full
```

代表性帧 20、150、330、465 覆盖片头、外景、舱内、片尾。全片保留每帧校验信息，兼容的已验证输出会被复用。超时后用**同一输入、同一设备、同一输出目录**重新提交 `full`；失败重试受 `RCR_RETRIES` 限制。修改镜头、分辨率、设备或环境后换一个新目录。暂不自动无限重排作业。建议预留至少 8 GB 服务同一输出目录，且不要把输出写到节点私有临时目录，否则换节点后无法续跑。

```bash
squeue -j JOBID
sacct -j JOBID --format=JobID,State,ExitCode,Elapsed,MaxRSS
ls output/flyby-mig/logs
```

作业成功不等于成片成功。全片入口是 `productions/flyby/cluster.py`，配置是 `deploy/slurm/flyby/test960.json`，最终文件为 `output/flyby-mig/flyby_960.mp4`，旁边的 `validation.json` 记录尺寸、时长、帧数和散列。需要再次核对时使用：

```bash
ffprobe -v error -count_frames -show_entries stream=codec_type,width,height,avg_frame_rate,nb_read_frames,duration -of json output/flyby-mig/flyby_960.mp4
ffmpeg -v error -xerror -i output/flyby-mig/flyby_960.mp4 -map 0 -f null -
```

实际分批渲染的入口也可直接在**已分配的计算节点**运行，例如 `python productions/flyby/cluster.py --mode single --frame 330 --output output/direct --jobs 2 --threads 2`。在集群上优先用 Slurm 包装脚本。

## 4. GPU 路线和验收边界

首轮用 **CPU RCR** 计算带 `skyTint`／`skyBand` 的窗外背景和 HDR 环境，**Blender CUDA Cycles** 只算飞船及舱内前景。现有 OpenCL 对这套蓝色天空没有完整支持；不为了跑 GPU 擅自删除物理／美术参数，也不把 MIG CUDA 能枚举等同于 OpenCL 已通过。见 [GPU.md](GPU.md)。旧的 OpenCL 测试作业可单独用 `sacct -j 51314297` 和对应日志核对；它不代表这部短片已经跑通。初次实际提交前建议根据代表性帧实测耗时再评估两小时够不够，超时就续跑，而不是降低已经冻结的镜头配置。
