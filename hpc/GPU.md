# A100 MIG 上的短片渲染

短片的 RCR 天空和环境贴图始终由 CPU 计算。`tools/short/render_layers.mjs` 用 Node.js 的工作线程调用 `src/index.js`。`RCR_DEVICE` 只控制 Blender Cycles 渲染的飞船和座舱前景。合成、编码和天空计算耗时都应单独统计，不能用前景加速比推算全片耗时。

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
  -P tools/short/flyby_ship.py -- "$testdir" render \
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

仓库另有 [OpenCL 工具](../GPU.md)。`tools/gpu.py` 经 PyOpenCL 枚举 GPU，按名称子串选择首个匹配项，默认匹配 NVIDIA。它不按 MIG UUID 核对分配。CUDA 枚举成功不能证明 OpenCL 可见或设备隔离正确。没有核实目标节点上的 OpenCL ICD、实例映射和内核运行结果，短片流程不调用该后端。

如需独立检查，在分配的节点和装有 PyOpenCL 的环境执行 `clinfo -l`，或在项目根目录执行下列只读探测。

```bash
PYTHONPATH=tools python3 - <<'PY'
from gpu import devices
for d in devices():
    print(d.platform.name, d.name, d.driver_version, d.global_mem_size,
          d.max_mem_alloc_size, "fp64", bool(d.double_fp_config))
PY
```

没有平台或 GPU、只能看到整卡、无法确认设备归属时，停止 OpenCL 测试。即使能枚举实例，仍需验证 FP64、内核编译和数值一致性。该后端按完整画幅分配三块主要缓冲，FP64 每像素 108 字节，FP32 每像素 60 字节。单块超过设备分配上限或三块合计超过所报显存的一半时，代码直接拒绝渲染。以上检查不影响短片的 CPU 天空路径。
