# 《越过视界》：光场、数值对照与交我算部署

这是第二阶段的独立入口。第一部的 `deploy/slurm/flyby/submit.sh` 仍只接收 480 帧参数；不要混用两个片子的缓存。以下均从仓库根目录运行。

## 1. 环境

- Linux 参考环境：Python 3.11.7、NumPy 2.2.6、Pillow 11.3.0、opencv-python-headless 4.12.0.88、Blender 4.5.17、FFmpeg / ffprobe（H.264、AAC）。用第一部的 [部署步骤](../../../deploy/slurm/flyby/DEPLOY.md) 取得依赖和字体。新分支检出后先执行 `git lfs install --local && git lfs pull && git lfs fsck`。若使用已有 Conda 环境，激活后显式设置 `RCR_PYTHON`，不要同时覆盖为另一套环境。
- 可选加速：`python -m pip install -r engines/kerr/backends/opencl/requirements-gpu.txt`（PyOpenCL 2026.1.5）。驱动必须提供 OpenCL ICD；FP64 与 mixed 需要 cl_khr_fp64。无需 CUDA C++ 编译器。Blender 设备 `RCR_DEVICE=CPU|CUDA|OPTIX` 和光线后端 `RCR_BACKEND=cpu|opencl` 分开选择。多适配器时用 `RCR_CL_MATCH=NVIDIA` 筛选名称；没有唯一匹配设备则报错，绝不自动换 CPU。须由 Slurm 先隔离 GPU，设备名筛选不代替权限隔离。
- 已有 Apptainer 镜像可用 `RCR_SIF=/绝对路径/rcr.sif`；镜像内部需能运行 Python 和相同依赖，设置容器内可用的可执行文件、字体路径。作业绑定当前仓库、GPU 时传递 `--nv` 和 CUDA_VISIBLE_DEVICES。未在真实校园容器中测试，不能把第一部的 Conda 成功记录当作容器验收。
- 本地无 GPU 的 Linux x86-64 可另建独立验证环境，安装 `pocl-binary-distribution==7.2` 和上述 PyOpenCL、NumPy、OpenCV；设 `RCR_CL_DEVICE=cpu`。这条命令只选择 **CPU OpenCL**。不要把验证 ICD 安装到生产 GPU 环境中。若缓存只读，设 `POCL_CACHE_DIR` 指向可写目录。作业脚本不接受 CPU 冒充 OpenCL GPU。

## 2. 光场与数值验收

`engines.kerr_infall.backends` 只在选择 OpenCL 后导入 PyOpenCL。相机局部单位方向按右、上、前排列；偏航向右为正，俯仰向上为正，角度单位度。经纬图中心为前向，背向接缝横向周期采样，纵向夹至极点。六个立方体面的法线为 ±X、±Y、±Z；`cubemap(size)` 给出方向，使用 `sample_pano(pano, dirs)` 从同一线性光场重投影。正式视角另作高分辨率定向追迹。EXR 为全浮点线性 RGB，方向和曝光不在 I/O 中改写。

```bash
export OPENCV_IO_ENABLE_OPENEXR=1
python -m unittest discover -s tests/deployment -t . -v
# 只在已取得设备的计算节点或自己的开发机执行：
RCR_TEST_OPENCL=1 python -m unittest discover -s tests/deployment -t . -v
python -m engines.kerr_infall.backends.parity --output output/check/parity.json --require fp64
```

核函数 `ks.cl` 用笛卡尔入射 Kerr–Schild 坐标、RK4、按局部坐标速度调节仿射步长。每次最多 65,536 条光线共用一组设备缓冲区，图像坐标不在分块时重置。统计的 `buffer_bytes` 只含显式缓冲区，不是总显存。记录每个案例的平均、最大积分步数与事件计时；最大与平均步数之差可用于排查负载不均，不直接等同于 warp 利用率。mixed 是 FP32 方向输入与结果存储、FP64 轨道积分。着色调用与参考算法相同的 NumPy 光谱模型，不宣称所有步骤都在 GPU 完成。

本轮远端 **PoCL 7.2 CPU** 比对（星空源模型 70c0ee9，步长 0.08）：Schwarzschild 和自旋 0.7 的 Kerr，分别取起点、穿越前后各 0.001 M、内部终点、强制过去截止与强制步数耗尽，每组 20×10 光线，三精度共 7,200 次。逐光线状态无分歧：背景 4,374、模型边界 426、无源 1,200、强制步数耗尽 1,200、数值失败 0；离散光源未启用。各模式最差案例：

|精度|方向最大欧氏误差|频移最大绝对误差|线性 RGB 最大分组 RMSE|结论|
|---|---:|---:|---:|---|
|FP64|8.53e-13|1.62e-13|7.80e-12|通过，默认|
|mixed|1.79e-6|9.89e-7|1.52e-5|通过该探针|
|FP32|5.65e-5|4.20e-5|1.38e-3|通过该探针；优先 FP64|

早期角向格点源模型下，FP32 最高分组 RGB RMSE 为 0.1783，未通过；更换星空模型后用同一组光线、同一门限复测，结果如上。几何误差未变，不能据此推断 FP32 对其他光源分布也可靠。

门限：每条状态一致；方向和频移分别对 FP64/mixed/FP32 小于 1e-8、2e-4、2e-3；RGB RMSE 对 FP64 小于 1e-6，另两档小于 0.01。测试不保证每个临界像素收敛，也不代表真实 NVIDIA 设备已通过。报告同时列出三种精度，退出码只反映 `--require` 指定的门限。实际 RTX 5060 Laptop、A100 MIG 和超算队列均待现场实测。

## 3. 提交与断点

以下命令分次执行，每次确认前一作业成功。不要在登录节点直接渲染，不要并发写同一输出目录。真实提交前确认本人有权限、预算和合规队列；此处只给出命令。

```bash
module load miniconda3/24.7.1 cuda/12.2.2
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$HOME/software/envs/rcr"
export RCR_PYTHON="$CONDA_PREFIX/bin/python"
export RCR_BLENDER="$HOME/software/blender/blender-4.5.17-linux-x64/blender"
export RCR_FFMPEG="$CONDA_PREFIX/bin/ffmpeg" RCR_FFPROBE="$CONDA_PREFIX/bin/ffprobe"
export RCR_FONT_SANS=/usr/share/fonts/google-droid/DroidSansFallback.ttf
export RCR_FONT_SERIF="$RCR_FONT_SANS" RCR_FONT_INDEX=0
export RCR_CPUS=8 RCR_JOBS=4 RCR_THREADS=8 RCR_MEM=32G
export RCR_PARTITION=debuga100 RCR_QOS=debug RCR_GRES=gpu:1 RCR_TIME=02:00:00
export RCR_BACKEND=opencl RCR_PRECISION=fp64 RCR_DEVICE=CUDA
RCR_DRY_RUN=1 bash deploy/slurm/beyond_the_horizon/submit.sh parity
bash deploy/slurm/beyond_the_horizon/submit.sh parity
bash deploy/slurm/beyond_the_horizon/submit.sh field horizon
RCR_PROFILE=draft RCR_STAGE=physics bash deploy/slurm/beyond_the_horizon/submit.sh single 312
RCR_PROFILE=test bash deploy/slurm/beyond_the_horizon/submit.sh proof
RCR_PROFILE=preview bash deploy/slurm/beyond_the_horizon/submit.sh full
RCR_PROFILE=test bash deploy/slurm/beyond_the_horizon/submit.sh range 0 120
# 完成其余 [120,1080) 各区间后：
RCR_PROFILE=test bash deploy/slurm/beyond_the_horizon/submit.sh encode
```

- `field exterior|horizon|interior` 与电影渲染分离，用基础配置步长 0.08、最多 1200 步，在三个世界线事件上分别计算 256×128 线性全景、六张立方体面、原始状态码 PNG 与步数/耗时统计。不会将异常像素作为物理阴影；有失败光线则非零退出。
- `draft` 在第 312 帧经过视界；前景观察方向逐帧追迹 240×135，再放大到 480×270 合成，仅 128×64 全景照明每 3 帧求解并插值，不是全分辨率逐像素验收。preview 为 480×270 / 12 fps / 540 帧；test 为 960×540 / 24 fps / 1080 帧；final 为 1920×1080 / 24 fps / 1080 帧。首帧编号 0，range 末端不含，proof 为 15 帧。批量作业请按学校规则选择队列。
- `RCR_STAGE=physics|composite|all`，composite 缺少有效物理缓存时拒绝运行。CPU 参考无需 OpenCL，设 `RCR_BACKEND=cpu RCR_PRECISION=fp64`；CPU 单独测试还可设 `RCR_DEVICE=CPU RCR_GRES=` 并选择允许的 CPU 分区。默认输出 `output/horizon-<profile>-<backend>-<precision>`，可用 `RCR_OUTPUT` 指定新的子目录。
- 每次有 OpenCL 追迹的批次先在该作业设备做三精度对照，所选精度不通过则不开始渲染。单个任务限定 2 小时，保留 30 秒退出余量。超时后检查日志并用原参数、原目录重新提交；`RCR_RETRIES` 默认 1，限 0–3，配置错误、锁冲突和超时不在本作业内重试。不同配置或代码版本应换目录。不要用新作业覆盖既有成片。
- 每次尝试写入 `jobs/<job>-<attempt>-<time>.json`：墙钟时间、子进程累计 CPU 秒、单个子进程最高 RSS、任务内各类输出字节数、帧耗时均值/峰值/p50/p90/p95/p99、失败光线与受影响帧数、重试编号。只汇总新写或修改的帧记录；重用物理记录时保留原物理成本，不可将这些时间累加成新作业耗时。预烘焙舱内响应的准备耗时独列，不按帧重复统计。失败退出可能未产出帧记录，需核对退出码和日志。
- NVIDIA 约每秒采一次进程组内的显存；MIG 若不能返回可归属读数则记 null，不能当成 0，也不是硬件峰值保证。实例小时为本次被监控进程持续时间乘分配实例数，不含 Slurm 外层开销；最终账务和超时以 `sacct -j JOBID --format=JobID,State,ExitCode,Elapsed,AllocCPUS,AllocTRES,TotalCPU,MaxRSS` 为准。

## 4. 本轮远端验证记录

没有提交真实 Slurm 作业。在本地模拟作业环境，用 3.11.7 的 Python、Linux 无头 Blender 4.5.17、CPU 参考算法执行脚本的 smoke 第 312 帧：16.77 秒（含 11.82 秒首次准备舱内响应），失败光线 0；再跑 0.83 秒，复用 1/1 帧。独立 256×128 视界探针在 r/M=1.7141428428542862 得到 29,558 条背景命中、3,210 条模型边界、0 条数值失败，耗时 8.35 秒；已生成六面 EXR 和状态图。该次耗时取自更换星空前的集成测试，不能作为 NVIDIA 性能预测。
