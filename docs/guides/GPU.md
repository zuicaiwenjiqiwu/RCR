# RCR v0.4 · GPU 渲染和实测

项目目录下的 runtime/ocl 是本机 Python 3.13 的私有依赖目录。使用现有 OpenCL 驱动，未更换 CPU 版 PyTorch 或安装 CUDA Toolkit。新机器需安装 Node、Python、NumPy、OpenCV 和支持 OpenCL 的驱动，另运行以下命令。

~~~powershell
python -m pip install --target runtime/ocl --no-deps -r engines/kerr/backends/opencl/requirements-gpu.txt
npm run gpu:test
npm run gpu
npm run gpu:preview
~~~

默认设备名匹配 NVIDIA，精度 fp64。以下命令可从项目根目录复现。末帧也参与渲染。

~~~powershell
node engines/kerr/cli/cli.js engines/kerr/examples/inclined.json output/inclined.json
python engines/kerr/backends/opencl/gpu-render.py output/inclined.json output/test engines/kerr/examples/cinema.json 0 143 --precision fp32
python engines/kerr/backends/opencl/gpu-render.py output/inclined.json output/intel engines/kerr/examples/cinema.json 48 --device Intel --precision fp64
python engines/kerr/backends/opencl/gpu-render.py output/inclined.json output/pano engines/kerr/examples/hero.json 48 --pano
python pipelines/hybrid/hybrid.py output/inclined.json engines/kerr/examples/hybrid.json output/opencl-hybrid 48 --gpu fp64
~~~

--pano 需要配置偶数 envWidth。linear 或全景模式会附带线性 PFM。混合渲染的 --gpu 控制 RCR 背景和环境贴图，Cycles 仍由 CPU 渲染。未指定 --gpu 的混合任务沿用旧路径。

## 实现和优化

- engines/kerr/backends/opencl/gpu-plan.js 复用 M01–M04 的曝光时刻、观察者标架、Carter 初值矩阵和 M07 的黑体表。每个子时刻仅发送 32 个标量，镜头光线或全天空方向由设备生成。
- engines/kerr/backends/opencl/kerr.cl 每条光线一个工作项，在私有状态中执行九变量 RK4 和盘面求交，保持 CPU 的步长、视界截止和约束阈值。失败减半步长重试，再失败直接报告错误。未启用激进的浮点重排选项。
- engines/kerr/backends/opencl/light.cl 在 GPU 上完成频移、光谱查表、程序星空、薄盘、光束变形估计和自适应细分。黑体表用于 100 K 到 100 万 K，低于下限为黑，高于上限报错。正常模式只下载每像素三通道 float32 和六个计数器。即使积分用双精度，HDR 落盘也和 CPU 一样使用 float32。
- engines/kerr/backends/opencl/gpu.py 复用上下文、显存和内核，按设备名、驱动、源码和编译参数缓存二进制。显存预算检查覆盖一次完整画幅的主要缓冲。工具未做分块，超预算画幅直接拒绝。engines/kerr/backends/opencl/gpu-render.py 用四路 CPU 线程对回传结果执行显示转换与 PNG 写盘，最多保留五个待写任务。
- 这台机器为 Core Ultra 9 285H，16 个逻辑处理器，约 31.4 GiB 可用物理内存总量。RTX 5060 Laptop GPU 报告 8151 MiB、26 个 OpenCL 计算单元，驱动 616.56。另有 Intel Arc 140T 共享内存核显。两者均实测支持双精度。针对 32、64、128、256 的工作组扫描，RTX 选 FP32 32、FP64 64，Intel 默认 64。差距较小，--group 可覆盖。

## 复测

~~~powershell
npm run gpu:bench
python engines/kerr/backends/opencl/gpu-bench.py output/inclined.json engines/kerr/examples/cinema.json output/gpu-test --device Intel
node engines/kerr/cli/cli.js engines/kerr/examples/flyby.json output/flyby.json
node engines/kerr/backends/opencl/cpu-reference.js output/flyby.json engines/kerr/examples/preview.json output/gpu-equatorial 38 3
python engines/kerr/backends/opencl/gpu-bench.py output/flyby.json engines/kerr/examples/preview.json output/gpu-equatorial
python engines/kerr/backends/opencl/gpu-full.py
~~~

重跑会更新对应结果。原始数据在 output/gpu-test 下的 NVIDIA-report.json、Intel-report.json、batch.json、full.json，赤道镜头在 output/gpu-equatorial。诊断差图为每像素最大线性绝对差乘 100 后截断到 0–1。

### 单帧计算

倾斜镜头 0、48、143 帧，480×270，两个快门时刻，步长参数 0.115，level 1。CPU 每帧预热一次、测三次，GPU 每帧预热一次、测九次，取合并中位数。CPU 单线程 renderFrame 使用 hdrOnly，GPU 含内核调度、同步、回传、数值检查和主机快门平均。均不计进程启动、计划生成及 PNG 导出。GPU 主光线列为设备事件时间，CPU 主光线包含相机计算和写出诊断数组，不能作为整帧加速比。

| 设备 | 主光线 ms | 完整线性 HDR ms |
|---|---:|---:|
| CPU JS 双精度 | 713.075 | 1389.403 |
| RTX FP32 | 0.375 | 4.908 |
| RTX FP64 | 15.297 | 57.006 |
| Intel FP32 | 1.137 | 6.821 |
| Intel FP64 | 31.414 | 86.762 |

### 实际交付耗时

同一台电脑顺序执行，CPU 用原有 engines/kerr/cli/render.js 最多 8 个工作线程。GPU 二进制已缓存，每次重新启动 Python 和 Node。墙钟含进程、上下文初始化、读取、计算、显示转换和文件输出，不含 MP4 封装。两条路径的 PNG 编码器不同。24 帧取三次中位数，144 帧及 1080p 各一次。1080p 使用 gpu-hd.json 单快门时刻、步长 0.075，另写 PFM。

| 任务 | CPU | RTX FP64 | RTX FP32 |
|---|---:|---:|---:|
| 36–59 帧 PNG | 5.794 s | 4.150 s | 2.262 s |
| 0–143 帧 PNG | 32.018 s | 11.232 s | 3.043 s |
| 1080p 第 48 帧 PNG + PFM | 10.157 s | 3.245 s | 2.323 s |

全片 CPU 与 FP64 都追迹 51,652,616 条光线。FP32 追迹 51,652,636 条，自适应阈值附近发生细分差异。笔记本未锁定功耗、频率或散热状态，数据适用于此次运行。对短任务，应参考包含进程开销的时间。

### 精度

CPU 对照只测同方程、同离散方法的实现差异。三个倾斜帧加赤道第 38 帧，共 892,800 条主光线，RTX 两种精度的终点类型都和 CPU 一致。倾斜第 48 帧，FP32 的天空角差 P99 为 1.05e-6 rad，最大 0.00218 rad，盘面半径误差 P99 为 1.96e-5 M，最大 0.1141 M。对应 FP64 最大角差 5.60e-12 rad，最大半径差 1.12e-10 M。临界轨道对舍入误差敏感。

1080p 第 48 帧线性 RGB 对 CPU 的 RMSE 为 FP64 9.34e-14，FP32 3.59e-5。完整 144 帧的 PNG 在编码视频前逐帧对比，FP64 最大通道差 1，FP32 最大 31，18,662,400 个时空像素中有 40 个至少一个通道偏差超过 5。PNG 量化和显示转换也会造成末位差异。

独立解析检验取静止 Schwarzschild 观察者 r=10M，步长参数 0.075。对阴影半角二分 30 次，与 $\arcsin(3\sqrt{3}\sqrt{0.8}/10)$ 比较。实测绝对误差 FP32 为 7.99e-8 rad，FP64 为 2.71e-8 rad。共同存在的截断误差无法由 CPU/GPU 一致性检验排除。
