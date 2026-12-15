# E33 · 归一化零测地线 OpenCL 诊断

对 E29 的负坐标时 RK4 作独立、可选的 OpenCL 移植。Python 只在固定半步时间格上预计算每个 Kerr–Schild 项的质量、旋转长度、中心与 boost，并准备初始状态。设备每条光线独立计算度规空间导数、状态和首个有限球面交点；主机在交点的插值时刻与位置复核 Euler 法向频率。缺省被明确选为 GPU；设备不可用会报错，不会切换到 CPU。当前只支持原 ADM-SKS V1 与 15M 窗口的相同中心视角，不支持 E31 的 V2、运动后处理或全路径 Jacobi。图的第三栏是与 CPU FP64 的数值差，不是物理模型误差。

在仓库根目录，使用已安装相应显卡驱动/OpenCL ICD 的 Python 环境：

```powershell
python -m pip install -r engines/binary_black_hole/requirements.txt -r engines/binary_black_hole/backends/opencl/requirements.txt matplotlib
python -m experiments.binary_black_hole.opencl_diagnostics.run output/e33-rtx --device gpu --match "RTX 5060" --n 32
```

运行成功会写 `validation.json`、两个精度的 `diagnostic_*.png` 和压缩状态阵列。精确比较用相同光线、步长 0.25M、预算 160M、半径 13M。预跑用对应的 `--n 6 --budget 52`。以 `--device cpu` 显式运行可用的 CPU ICD。专项测试用 `RCR_BBH_OPENCL_TEST=cpu` 或 `gpu`（Windows PowerShell 例如 `$env:RCR_BBH_OPENCL_TEST = 'gpu'`）；可另设 `RCR_CL_MATCH`。缺省测试只校验数据布局与候选限制。

对 898M 的 32² 图，以相同像素分类、有限频率完整、共同球面点最大位置差 <0.001M、对数频率最大差 <0.001 为此诊断门槛；不是生产或各视角通行证。FP64 门槛失败程序返回非零，FP32 对照始终记录是否通过，默认不因此丢失 FP64 产物。

| 云端 PoCL 7.2 / Xeon 8573C，32² | FP64 | FP32 |
|---|---:|---:|
| 有限球面交点 / 未决 | 733 / 291 | 733 / 291 |
| 与 CPU FP64 状态不同 | 0 | 0 |
| 交点误差 P95 / 最大，M | 3.05e−10 / 2.82e−7 | 0.262 / 25.91 |
| 对数频率差最大值 | 2.06e−9 | 0.506 |
| 内核时间，s | 0.518 | 0.471 |

同次 CPU 参考用时 13.07s；OpenCL 调用含主机操作分别 1.26s、3.46s，编译缓存未做冷暖平衡。因此这些数据仅供复现诊断，不用于声称 GPU 加速比例。不能只用分类一致来验收 FP32；步长为 1e−4M 的度规空间差分在 FP32 受相消影响，临界光线尤其敏感。保留 FP64 作为通过验证的精度，不把 FP32 用于关键帧结论。见[完整 JSON](results/pocl_898.json)和 [FP64 诊断图](results/pocl_898_fp64.png)。


## Windows RTX 5060 实测

NVIDIA GeForce RTX 5060 Laptop GPU（616.56），同一份 898M、32²、160M 诊断图：

| 指标 | OpenCL FP64 | OpenCL FP32 |
| --- | ---: | ---: |
| 背景球交点 / 未决 | 733 / 291 | 734 / 290 |
| 相对 CPU FP64 的分类差异 | 0 | 1 |
| 共同背景终点最大差 / M | 5.11e−8 | 15.69 |
| 对数频率最大差 | 3.77e−10 | 0.459 |
| 端到端追迹调用（含启动和传输）/ s | 0.837 | 0.766 |

同机 NumPy CPU FP64 参考用时约 5.88s，本次 32² 算例约 7 倍；没有外推到生产分辨率。GPU FP64 专项测试通过，FP32 没过精度门槛。见[验证 JSON](results/rtx5060_898.json)和 [FP64 诊断关键帧](results/rtx5060_898_fp64.png)。
