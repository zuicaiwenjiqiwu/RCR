# 《越过视界》球形罩｜交我算实渲

这是已选定的球形罩、自然转头版本，不是 20 秒《掠过黑洞》。正式文件目标 **1920×1080、24 fps、1080 帧、45 秒**。先用 960×540 验证帧外观和设备，再用 1080p 代表帧实测。云端 PoCL 不等于 NVIDIA；旧片 18 分 50 秒和低清样片耗时不能外推为本片时长。

## 1. 在已部署的目录旁导入，不覆盖旧工程

将交付 ZIP 解压，在 Windows PowerShell 用下面的命令上传 Git bundle，把变量值换成你的超算账号：

```powershell
$HpcUser = "你的超算用户名"
scp .\RCR-spherical-hpc.bundle "${HpcUser}@sylogin.hpc.sjtu.edu.cn:~/"
```

在思源一号登录节点执行。若旧仓库不在 `$HOME/projects/RCR-hpc`，替换第一行路径：

```bash
cd "$HOME/projects/RCR-hpc"
git fetch origin hpc/flyby-slurm
git bundle verify "$HOME/RCR-spherical-hpc.bundle"
git fetch "$HOME/RCR-spherical-hpc.bundle" refs/heads/phase02/spherical-hpc:refs/heads/phase02/spherical-hpc
git worktree add ../RCR-spherical-hpc phase02/spherical-hpc
cd ../RCR-spherical-hpc
git lfs install --local && git lfs pull && git lfs fsck
git log -1 --oneline
```

## 2. 复用上次的环境，先做调试作业

```bash
module load miniconda3/24.7.1
module load cuda/12.2.2
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$HOME/software/envs/rcr"
source hpc/phase02/spherical-env.sh
"$RCR_PYTHON" -c "import numpy,cv2,PIL,pyopencl"
"$RCR_BLENDER" --version | head -1
"$RCR_FFPROBE" -version | head -1
RCR_DRY_RUN=1 bash hpc/phase02/submit.sh single 624
RCR_TIME=00:10:00 bash hpc/phase02/submit.sh parity
```

如果唯一缺少的是 PyOpenCL，先检查已验证的 Conda 环境或按 `tools/requirements-gpu.txt` 安装；不要把云端的 CPU PoCL 装进生产 NVIDIA 环境。缺库、CUDA 选择失败或 FP64 对照失败时，不先跑全片，也不要把 FP32 当作应急替代。当节点上存在多个可见 GPU 时，确认分配号并查 [HPC 文档](hpc.md)。

**等 parity 完成、`passed` 为 true 后**，再投单帧：

```bash
bash hpc/phase02/submit.sh single 624
```

该帧是 26 秒过外视界。单帧通过，再运行 `RCR_TIME=01:30:00 bash hpc/phase02/submit.sh proof`，共 15 帧，含正视、左右窗和过界前后。核对 `cut/` 画面、日志、`jobs/` 的峰值采样与 `diagnostics/perspective` 中的 `counts[4:6]` 均为零；MIG 如果无法读取显存，报告记为空而非 0，结合 CUDA 日志判断。

## 3. 正式分辨率与续跑

先用 **新目录**实测正式分辨率单帧；之后在学校允许的正式计算分区运行全片。学校手册规定 `debuga100` 用于短时间调试，不用于批量完整计算；不要擅自把正式任务拆开反复挤进调试队列。[交我算用户手册](https://docs.hpc.sjtu.edu.cn/_static/hpcmanual.pdf#page=120)

```bash
export RCR_PROFILE=final RCR_OUTPUT=output/horizon-spherical-final
RCR_TIME=01:30:00 bash hpc/phase02/submit.sh single 624
```

若在 MIG 上 1080p/CUDA 样帧因显存失败，保留日志。可以调正式全卡 GPU，或另外开新目录，把 Blender 前景用 `RCR_DEVICE=CPU` 先验一帧，同时保留 `RCR_BACKEND=opencl` 做 GPU 物理追迹，不要在旧输出里混用两个 Blender 设备。**正式队列、QoS 和 GPU 配额以自己的授权为准**，例如先用 `scontrol show partition a100` 核对，再把适用的实际值填入环境。

```bash
# 以下在确认适用的正式分区与 QoS 后运行；不要照抄示例占位符。
export RCR_PARTITION=你的正式分区 RCR_QOS=你的正式QoS
export RCR_TIME=02:00:00
# 用实测吞吐量决定分段长度。以下是第一段示例，范围右端不包含。
bash hpc/phase02/submit.sh range 0 60
# 等前段结束并查看结果，再提交下一段 60 120，直至 1080；不并发写同一输出。
# 同配置同目录重提交可续跑，不会覆盖已验证帧。
# 1080 个帧全部完成后：
bash hpc/phase02/submit.sh encode
```

正式成片：`output/horizon-spherical-final/final_video.mp4`。技术验收先核对 `validation.json`：1920×1080、24/1、1080 帧、45 秒以及 SHA-256。用 `sacct -j JOBID --format=JobID,State,ExitCode,Elapsed,MaxRSS,AllocTRES` 查每段资源数据。实际运行时间、显存和收费均未预估为已证实结果。
