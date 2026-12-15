# A100 MIG 上的短片渲染

短片的 RCR 天空和环境贴图始终由 CPU 计算。`productions/flyby/rendering/render_layers.mjs` 用 Node.js 的工作线程调用 `engines/kerr/src/index.js`。`RCR_DEVICE` 只控制 Blender Cycles 渲染的飞船和座舱前景。合成、编码和天空计算耗时都应单独统计，不能用前景加速比推算全片耗时。

| RCR_DEVICE | Cycles 行为 |
| --- | --- |
| CPU（默认） | 使用 CPU，不探测 GPU |
| CUDA | 启用 Cycles 能枚举的可见 CUDA GPU，关闭 CPU 混合渲染 |
| OPTIX | 仅启用可见的 OptiX GPU，需单独验证 |

## 在分配到的计算节点上验证

建议从 CUDA 开始。在项目根目录、与正式作业相同的运行环境中执行以下 Bash 命令。使用 Apptainer 时在带 `--nv` 的容器内运行。沿用调度器分配的 `CUDA_VISIBLE_DEVICES`。不要用整卡编号覆盖 MIG 分配。

```bash
set -euo pipefail
nvidia-smi -L
nvidia-smi --query-gpu=name,driver_version --format=csv
printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES-<unset>}"
blender=${RCR_BLENDER:-blender}
"$blender" --version
mkdir -p output
testdir=$(mktemp -d output/cycles-test.XXXXXX)
export RCR_DEVICE=CUDA
"$blender" -b --factory-startup --disable-autoexec --python-exit-code 1 \
  -P productions/flyby/rendering/flyby_ship.py -- "$testdir" render \
  --width 160 --height 90 --samples 1 --first 84 --last 84 \
  2>&1 | tee "$testdir/render.log"
grep -F "[RCR] Cycles device=$RCR_DEVICE" "$testdir/render.log"
test -s "$testdir/frames/0084.png"
```

检查日志中的设备名称、退出状态及 PNG 内容。选择设备的日志仅说明枚举与配置成功，实际渲染还要加载内核并分配显存。设备类型无效、后端缺失或无匹配设备都会报错。`--python-exit-code 1` 让 Blender 将 Python 异常传递给作业脚本。改用 CPU 或 OPTIX 可重新运行上面的命令，每次使用新目录以排除旧帧干扰。实际分辨率下还应各测一帧飞船和座舱，检查峰值显存与完整耗时。低分辨率测试仅覆盖飞船前景。

## 兼容性判断

- A100 的计算能力为 8.0，未配备 RT Core。[NVIDIA 的 A100 架构说明](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/) 和 [Blender 4.5 GPU 手册](https://docs.blender.org/manual/en/4.5/render/cycles/gpu_rendering.html) 表明它达到 CUDA 和 OptiX 的计算能力门槛，545.23.08 也高于手册列出的 OptiX 驱动下限 535。MIG 实例上的 OptiX 可用性和收益仍需实测。
- 按 [NVIDIA MIG 规格表](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/supported-mig-profiles.html)，A100 40 GB 的 `1g.5gb` 约占整卡显存的 1/8、SM 的 1/7。可用显存还受运行时开销影响。按 [MIG 枚举规则](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/mig-device-names.html)，R545 下单个 CUDA 进程只能枚举一个 MIG 实例。不要按整卡预算安排多个 Blender 进程。
- Linux 545.23.08 是 [CUDA 12.3 Update 2 对应驱动版本](https://docs.nvidia.com/cuda/archive/12.3.2/cuda-toolkit-release-notes/)。[CUDA 12.x 次版本兼容性](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) 对新驱动功能和 PTX 即时编译有限制。若出现驱动过旧、PTX 版本或内核加载错误，保留日志，换用兼容的 Blender 构建或节点，或显式选择 CPU。容器仍依赖宿主机驱动。

## 现有 OpenCL 后端的边界

仓库另有 [OpenCL 工具](../../../docs/guides/GPU.md)。`engines/kerr/backends/opencl/gpu.py` 经 PyOpenCL 枚举 GPU，按名称子串选择首个匹配项，默认匹配 NVIDIA。它不按 MIG UUID 核对分配。CUDA 枚举成功不能证明 OpenCL 可见或设备隔离正确。没有核实目标节点上的 OpenCL ICD、实例映射和内核运行结果，短片流程不调用该后端。

如需独立检查，在分配的节点和装有 PyOpenCL 的环境执行 `clinfo -l`，或在项目根目录执行下列只读探测。

```bash
PYTHONPATH=tools python3 - <<'PY'
from engines.kerr.backends.opencl.gpu import devices
for d in devices():
    print(d.platform.name, d.name, d.driver_version, d.global_mem_size,
          d.max_mem_alloc_size, "fp64", bool(d.double_fp_config))
PY
```

没有平台或 GPU、只能看到整卡、无法确认设备归属时，停止 OpenCL 测试。即使能枚举实例，仍需验证 FP64、内核编译和数值一致性。该后端按完整画幅分配三块主要缓冲，FP64 每像素 108 字节，FP32 每像素 60 字节。单块超过设备分配上限或三块合计超过所报显存的一半时，代码直接拒绝渲染。以上检查不影响短片的 CPU 天空路径。

应用侧还存在成片兼容性限制：`productions/flyby/rendering/render_layers.mjs` 将 `skyTint`、`skyBand` 用于天空和环境光；旧 OpenCL 着色器 `engines/kerr/backends/opencl/light.cl` 未实现这两个参数，`pipelines/hybrid/hybrid.py --gpu` 遇到任一参数会直接拒绝。删掉参数能绕开拒绝，但会改变画面，不是同一短片的部署方案。优先保留 CPU 生成的天空与环境光，仅在独立验收后启用 CUDA Cycles 前景；CUDA 失败时用显式 `RCR_DEVICE=CPU` 和独立输出目录复测，不混用同一续渲染目录。

OpenCL 需要宿主机匹配的 NVIDIA 用户态库、ICD loader 和 vendor ICD。Apptainer 的 `--nv` 不应视为 OpenCL 已可用；若容器内缺 vendor ICD 且集群允许，按 [Apptainer OpenCL 指南](https://apptainer.org/docs/user/latest/gpu.html#opencl-applications) 在同一镜像与 Slurm 分配中加 `--bind /etc/OpenCL:/etc/OpenCL:ro`，再执行 `clinfo -l`，不在登录节点试跑内核，也不自行安装驱动。`double_fp_config` 非零只是能力声明，`kerr.cl` 的 `cl_khr_fp64` 和编译参数仍需实测；建议选旧示例的一帧先比 FP64 与 JS CPU 参考，再测 FP32，关注阴影边缘、盘面交点和线性 HDR 偏差。既有笔记本实测不能代替该节点验证。

960×540 时三块主要 OpenCL 缓冲约为 FP64 **53.39 MiB**、FP32 **29.66 MiB**，远低于此作业报告的 4864 MiB。这不是整条管线的峰值：环境图可能采用不同尺寸，还需考虑驱动、LUT、宿主内存，以及 Cycles 的场景、纹理、加速结构与降噪开销。首轮每个实例只跑一个 Blender 进程。若分配记录只显示 `COMPLETED / 0:0`（如先前的 `rcr_ocl_test`），不能仅凭退出码确认实例映射、FP64 或相同画面的渲染成功；需结合设备、内核及产物日志。
