# E36 / E39 · 解析导数、混合精度与设备验收

仅做数值诊断，默认仍为 E33 中心差分。新分支只支持冻结 V1、15M 的已对齐自旋 ADM 轨道，不覆盖实验性 V2。单位、符号、有限球面和积分约定见 [E29](../round4_optics/README.md) 与[度规定义](../../../engines/binary_black_hole/README.md)。未决仍记为 0，不能标为捕获。

## E36 数学与实现

固定坐标时刻，令 X 是瞬时 boost 后的坐标，u=R²，b=X·X−a²，D=√(b²+4a²Z²)。由 u²−bu−a²Z²=0 得

    du = 2 (u X·dX + a² Z dZ) / D
    dR = du / (2R)
    d(2H) = 2H [3 dR/R − 2(u du + a² Z dZ)/(u²+a²Z²)]

对静止系 KS 零协向量各分量使用商法则，再乘固定 boost 雅可比。由此直接构造每个 2H l⊗l 的微分。双项 ADM 重建时，令 B 为协变 shift、v=γ⁻¹B，S 为两个未重建 KS 的 00 扰动之和。由 g₀₀=Bᵀv−1/(1+S) 得

    dg₀₀ = 2vᵀ dB − vᵀ(dγ)v + α⁴ dS.

单项沿用单 Kerr 原式。CPU 侧 [analytic.py](../../../engines/binary_black_hole/physics/analytic.py) 显式给出三组四维协变度规空间导数；设备侧 [analytic.cl](../../../engines/binary_black_hole/backends/opencl/analytic.cl) 直接计算 kᵀ(dg)k，不构造完整梯度或差分点。只算空间导数，不求时间偏导；轨道与 boost 在每个 RK4 半步重采样。坐标盘/失效状态不能补黑。该实现没有声称退化盘附近的数值稳定性。

- API：原 `normalized.trace` 增加 `derivative="analytic"`，缺省 `"central"`，后者允许 `stencil` 扫描。精度 `fp64`、`mixed`、`fp32` 必须分别验收。
- 混合路径只在设备**写出**十个浮点量时使用 FP32；起始态、轨道、度规、四阶推进、投影和终止分类仍在 FP64。每条射线浮点写回从 80B 到 40B，状态仍为 4B；不声称总显存或算术耗时减半。在主机按写出的球面状态重算频移。
- 显式按设备类型、唯一名称匹配，不允许 GPU 不可用时回退 CPU。对比以 E29 CPU FP64 为准，状态差必须为 0、无失效、有限交点频率完备、交点最大差及对数频率最大差各小于 0.001（M 或无量纲），沿用 E33 图像诊断门槛。该门槛不保证其他时间、光线、辐射路径和视角。主命令以解析 FP64 决定返回值；必须单独读每个其他模式的布尔值。记录未决光线对数能量差，不把它当作可见性上界。

## 复现与实测

在根目录安装原引擎依赖与 `engines/binary_black_hole/backends/opencl/requirements.txt`，确保 ICD 和设备映射正常：

~~~bash
python -m experiments.binary_black_hole.analytic_optics.run output/e36-v1 --device cpu --n 32 --budget 160 --step .25
python -m experiments.binary_black_hole.analytic_optics.run output/e36-wide --device cpu --n 32 --budget 160 --step .25 --model wide
python -m experiments.binary_black_hole.analytic_optics.refine output/e36-refine --device cpu
RCR_BBH_OPENCL_TEST=cpu python -m rcr test binary_black_hole
~~~

在 Windows PowerShell 运行设备对照时改用：

~~~powershell
python -m experiments.binary_black_hole.analytic_optics.run output/e36-rtx --device gpu --match "RTX 5060" --n 32 --budget 160 --step .25
~~~

CPU 完整梯度对照：64 个固定随机方向、半径覆盖 1–12M、两套窗口、450/800/875/895/898/910M 六个切片。每个点以 max(1, max|解析导数分量|) 归一化。半宽 10⁻⁵M 下全体最大差 4.66×10⁻¹⁰；更小间距有时受舍入限制。

下表为 **PoCL 7.2 CPU ICD** 的数据，不是 A100。898M、32²、160M、步长 0.25M，V1 与 15M 的有限球面交点分别为 733、737；各模式相对 CPU 的分类差均为零，然而 FP32 仍无法通过。时间为同进程第二次调用，排除了首次编译但包括节点竞争；不能外推电影耗时。

| 模式 | 最大交点差 V1/15M（M） | 最大对数频率差 V1/15M | 内核时间 V1/15M（s） | 门槛 |
|---|---:|---:|---:|---|
| 原差分双精度 | 2.82e−7 / 2.09e−7 | 2.06e−9 / 2.69e−9 | 0.829 / 0.759 | 通过 |
| 解析双精度 | 1.68e−5 / 7.39e−5 | 1.23e−7 / 1.56e−6 | 0.316 / 0.355 | 通过 |
| 解析混合写回 | 1.69e−5 / 7.37e−5 | 1.33e−7 / 1.56e−6 | 0.409 / 0.290 | 通过 |
| 解析单精度 | 0.0228 / 0.0400 | 1.68e−4 / 0.00140 | 0.325 / 0.290 | 不通过 |

CPU 参考和原 OpenCL 使用相同有限差分，故原双精度与参考更接近不等于它更准确。在固定步长下把 OpenCL 差分半宽由 2e−4、1e−4、5e−5 缩至 2.5e−5M，V1 与解析路径的最大交点差由 6.57e−5、1.66e−5、3.48e−6 降至 9.03e−7M；宽窗由 2.95e−4 降至 4.55e−6M，与中心差分偏差相符。单独将解析路径的步长减半，V1/宽窗最大交点变化 0.00619/0.01468M，分类未变。这比导数实现之间的差异大，包含积分和弦插值定位误差。选择解析 FP64 做下一步对照，混合写回限于已验证的诊断，不将单精度作为正式候选。

原始数据：[V1](results/pocl_v1.json) · [15M](results/pocl_wide.json) · [差分与步长分离](results/pocl_refinement.json)。

## E39：A100 MIG 1g.5gb（未实测）

已完成脚本语法和提交参数预演，未访问超算、未提交实际作业。登录节点激活已有 Python 环境，确保包含 NumPy、SciPy、PyOpenCL，使用指向同一仓库的共享工作目录。按站点最新规定核实分区、QOS、调试限额；脚本只请求 15 分钟、1 个 GPU、4 CPU、8G 内存，不提交全片。默认只打印参数。

~~~bash
bash deploy/slurm/binary_black_hole/e39.sh --dry-run
# 本人确认资源允许后才执行：
bash deploy/slurm/binary_black_hole/e39.sh --submit
~~~

只接受唯一可见、名称含 A100 和 MIG、显存 4–6GiB 的设备；不匹配时停止，请核对分配而不是转到整卡。每种窗口独立输出到 `output/e39/<jobid>/{v1,wide}/validation.json`。先核对 `validated_analytic64` 和原差分门槛，再对照三次样本中的后两次内核/墙钟时间、驱动和缓冲区字节数。混合结果要独立检查。若排队或验证失败，不自动续投。通过此诊断也不授权或启动 960 帧生产。
