# 四层火莲花低分辨率预演

沿用[九瓣白热版](lotus_fire.md)的曲面族、火焰纹理与无描边调色。增加外侧两圈，调整各圈尺寸以装入 1.6 m 的计算域。新增两圈的局部方位角分别压缩至原六瓣的 6/9 和 6/12，错开各圈的瓣尖。采用参数化源面，允许搭接，没有求解固体接触。

| 由外到内 | 全开尖端半径（m） | 开放区间（s） | 最大供料（归一化 m³/s） |
|---|---:|---:|---:|
| 12 瓣 | 0.678 | 0.45–2.65 | 0.164 |
| 9 瓣 | 0.558 | 1.60–3.80 | 0.122 |
| 6 瓣 | 0.441 | 2.74–4.94 | 0.082 |
| 3 瓣 | 0.323 | 3.89–6.09 | 0.042 |

相邻层间隔 1.14677 秒，对应外侧一层瓣尖径向行程的 70%。每层在开动前最多 0.55 秒预燃。莲心独立持续供料 0.008。五组共用一个流场，重新计算全部 168 帧。每瓣 32×20 个源样点，莲心 512 个。CPU FP64，64³ 网格，格距 2.5 cm，MacCormack 限幅平流、涡量增强 6、引导 4、喷速 0.76 m/s，CFL 参数 0.85，每帧至少 8 子步。

每个视角取 288² 条光线，每条 160 段。艺术合成用 72×48 个四边形描述每瓣，根据各层投影覆盖范围柔化其后方火焰。该遮暗与莲心显色属于后期。主镜头俯角由 34° 升至 57°，方位角由 8° 转到 60°。另设固定俯视。两路均为 480×480、24 fps、7 秒。

## 复跑

仓库根目录执行，依赖见 [Pyro](../../../engines/pyro/README.md)。使用未占用的目录。

~~~powershell
$dir = 'output/lotus_four_replica'
$ff = 'runtime/ffmpeg-btbn/ffmpeg-master-latest-win64-gpl/bin/ffmpeg.exe'
$env:NUMBA_NUM_THREADS = '8'
python -m experiments.pyro.fire_lotus.lotus_layers $dir
$run = python -m rcr run pyro simulate --config "$dir/lotus.json"
$env:NUMBA_NUM_THREADS = '5'
python -m experiments.pyro.fire_lotus.lotus_layers_render $run "$dir/preview" --ffmpeg $ff
& $ff -nostdin -n -framerate 24 -i "$dir/preview/bloom/%04d.png" -framerate 24 -i "$dir/preview/zenith/%04d.png" -filter_complex hstack=inputs=2 -frames:v 168 -c:v libx264 -crf 14 -pix_fmt yuv420p -movflags +faststart "$dir/preview/paired.mp4"
python -m rcr test pyro
~~~

## 螺旋错位版

保留原四层结构与径向开度，令 $k=0,1,2,3$ 从内到外，$j$ 从零开始计数。花瓣的方位角为

$$
\theta=90^\circ+3^\circ k+360^\circ j/N_k+\delta\theta+
47^\circ(r/0.678\,\mathrm{m})^{1.35}.
$$

这里 $\delta\theta$ 保留花瓣相对自身轴线的横向包裹和原有的小幅偏转，$r$ 为顶点到花轴的距离。顶点的半径和高度保持不变。径向偏转随花瓣展开逐渐显现，固定俯视下由根至尖向逆时针方向弯曲。全开时各圈首瓣的尖端方位依次约为 108°、121°、133°、147°。每圈瓣数不同，相邻两圈没有逐瓣一一对应关系。

按新曲面重算面积权重、切向喷射方向及耦合流场，保持每组供给与相机时间轴不变。源档中的 spiral 标记供渲染脚本核对。旧档缺少标记时按原版处理。双视角的艺术调色沿用原四层版。以下命令接续上节，$dir 指向原四层版。

~~~powershell
$s = 'output/lotus_spiral_replica'
$env:NUMBA_NUM_THREADS = '8'
python -m experiments.pyro.fire_lotus.lotus_layers $s --spiral
$run = python -m rcr run pyro simulate --config "$s/lotus.json"
$env:NUMBA_NUM_THREADS = '5'
python -m experiments.pyro.fire_lotus.lotus_layers_render $run "$s/preview" --spiral --ffmpeg $ff
& $ff -nostdin -n -framerate 24 -i "$dir/preview/zenith/%04d.png" -framerate 24 -i "$s/preview/zenith/%04d.png" -filter_complex hstack=inputs=2 -frames:v 168 -c:v libx264 -crf 14 -pix_fmt yuv420p -movflags +faststart "$s/preview/comparison.mp4"
~~~

## 螺旋偏角减半

以每瓣的径向基准 $\beta_j=90^\circ+360^\circ j/N_k$ 为零偏角。对原螺旋曲面的每个横截面，取其中线方位 $\theta(u,0)$。新方位为

$$
\theta_s(u,v)=\theta(u,v)+(s-1)[\theta(u,0)-\beta_j].
$$

本次 $s=0.5$。每个横截面绕花轴刚性转动，保留瓣宽、半径、高度及径向开度。花瓣中线的偏角和相邻层首瓣的方位差均减半。全开时测量中线尖端相对根部的方位差，逐层取平均，从内至外由 16.13°、24.91°、34.33°、44.68° 变为 8.07°、12.46°、17.16°、22.34°。源组供给和关键帧时刻与原螺旋版逐项相同。两版分别计算流场。

源生成与成像均传入同一比例。仅使用 `--spiral` 时默认 $s=1$，兼容原螺旋源档。以下命令中的 `$s` 指向上一节的原螺旋目录。

~~~powershell
$half = 'output/lotus_half_spiral_replica'
$env:NUMBA_NUM_THREADS = '8'
python -m experiments.pyro.fire_lotus.lotus_layers $half --spiral --spiral-scale 0.5
$run = python -m rcr run pyro simulate --config "$half/lotus.json"
$env:NUMBA_NUM_THREADS = '5'
python -m experiments.pyro.fire_lotus.lotus_layers_render $run "$half/preview" --spiral --spiral-scale 0.5 --ffmpeg $ff
& $ff -nostdin -n -framerate 24 -i "$s/preview/zenith/%04d.png" -framerate 24 -i "$half/preview/zenith/%04d.png" -filter_complex hstack=inputs=2 -frames:v 168 -c:v libx264 -crf 14 -pix_fmt yuv420p -movflags +faststart "$half/preview/comparison.mp4"
~~~

## 同层花瓣的前后关系

沿用偏角减半版的流场和曲面。用户提供的低机位截图仅用于观察相邻花瓣的明暗。原调色按整圈计算阴影，无法区分同圈相邻瓣。加入 `--separate` 后，从可见曲面的深度和瓣号出发，沿八个方向寻找约 16 像素内的相邻瓣，仅在同圈不同瓣交界处根据距离和前后关系计算衰减。后方一侧衰减更多，软化后与火焰一起扰动。用瓣面横向坐标控制宽亮区和较暗的侧面，前 2.9 秒内逐渐撤去对花苞的额外提亮。没有沿边界添加亮线。

这是 480×480 画面的艺术处理。深度来自可见瓣面，无法恢复完全被挡住的花瓣。低机位俯角 13°、方位角 5°，花苞阶段便于观察前后关系，盛开后前排会挡住部分后排。主镜头和俯视的相机参数保持原值。

以下命令复用上一节的半偏角模拟目录 `$run`。

~~~powershell
$out = 'output/lotus_petal_depth_replica'
python -m experiments.pyro.fire_lotus.lotus_layers_render $run $out --spiral --spiral-scale 0.5 --separate --views bloom zenith low --ffmpeg $ff
& $ff -nostdin -n -framerate 24 -i "$half/preview/bloom/%04d.png" -framerate 24 -i "$out/bloom/%04d.png" -filter_complex hstack=inputs=2 -frames:v 168 -c:v libx264 -crf 14 -pix_fmt yuv420p -movflags +faststart "$out/comparison.mp4"
~~~

## 1024×1024 主镜头

使用同一半偏角 64³ 流场及独立瓣面明暗处理。每帧 1024² 条正交射线，每条 256 个中点，积分区间 2.8 m。曲面深度、瓣号、火焰纹理均在 1024² 像素重新计算。纹理坐标、火舌长度及接触阴影采样距离按画幅归一化，末端软化半径随尺寸比例的平方根变化。原 480 版默认参数不变。

可选的 [OpenCL 投影](../../../experiments/pyro/fire_lotus/lotus_project.py)依赖 PyOpenCL 和 GPU 驱动。已安装 PyOpenCL 的环境可省略 PYTHONPATH 设置，也可用 `python -m pip install pyopencl`。省略 `--gpu NVIDIA` 时使用 CPU FP64 投影。指定 GPU 时按名称子串匹配唯一设备，失败即报错。合成在 CPU 上执行，FFmpeg 使用 libx264、CRF 14、yuv420p。

~~~powershell
$env:PYTHONPATH = 'runtime/ocl'
$env:PYOPENCL_NO_CACHE = '1'
python -m experiments.pyro.fire_lotus.lotus_layers_render $run output/lotus_1024_replica --spiral --spiral-scale 0.5 --separate --size 1024 --gpu NVIDIA --views bloom --ffmpeg $ff
~~~

本机运行复用 `output/engines/pyro/20261222-165750_lotus_389c54e6`。GPU 为 RTX 5060 Laptop。第 30、88、149 帧（从 0 编号）线性 BGR 全图相对 $L_2$ 差异分别为 $1.40、1.26、1.12$ 乘 $10^{-6}$，基准为同分辨率同积分段数的 CPU FP64。GPU 为 FP32。对应三张 480 版 CPU 回归画面逐像素一致。第 149 帧投影函数单独计时，预热一次后三次中位数为 CPU 6 线程 650 ms、GPU 11.8 ms（含主机和设备间复制）。与成片并行运行，不含编译、读盘、艺术合成与编码，不能作为整片加速比。

## 256³ 流场

使用 [OpenCL MAC 求解器](../../../engines/pyro/README.md#opencl-单精度求解) 从静止冷场计算 7 秒。复用 `output/lotus_half_spiral/source.npz` 的 169 个源关键帧、19,712 个样点、原有喷射速度与五组供给。半偏角和 70% 联动不变，摄像机及艺术后期保持上一版设置。每帧 1024² 条光线，每条 512 段，采样间隔 5.47 mm，小于网格间距 6.25 mm。每帧三份 FP32 标量合计 192 MiB，全片约 31.5 GiB，另需预留线性图及影片空间。

下列命令在仓库根目录运行。已有 PyOpenCL 时可以省略第一行。清理原始流场和中间产物后，使用下列命令重新生成半偏角源文件。三个输出目录均使用未占用的路径。

~~~powershell
$env:PYTHONPATH = 'runtime/ocl'
$env:PYOPENCL_NO_CACHE = '1'
$env:PYRO_GPU = 'NVIDIA'
$ff = 'runtime/ffmpeg-btbn/ffmpeg-master-latest-win64-gpl/bin/ffmpeg.exe'
$fields = 'output/lotus_256_fields_replica'
$film = 'output/lotus_256_1024_replica'
$source = 'output/lotus_256_source_replica'
python -m experiments.pyro.fire_lotus.lotus_layers $source --spiral --spiral-scale 0.5
python -m engines.pyro.gpu "$source/lotus.json" $fields --resolution 256 --device NVIDIA
python -m experiments.pyro.fire_lotus.lotus_layers_render $fields $film --spiral --spiral-scale 0.5 --separate --size 1024 --gpu NVIDIA --views bloom --steps 512 --ffmpeg $ff
python -m rcr test pyro
~~~

旧片使用 CPU FP64 64³ 流场和每射线 256 段。新片同时改变浮点精度、流体网格、实际 CFL 子步与成像采样。该对比用于画面验收，不能隔离单项误差。两个版本仍使用相同密度的源面样点，固定物理尺度的速度引导和相同的艺术纹理。

试算在 32³ 网格使用同一组莲花源，从 4 秒姿态的静止冷场出发，步长 0.002 秒。5 步后与 CPU 的燃料、热量和速度分量最大绝对差分别约为 $7.40\times10^{-7}$、$6.30\times10^{-8}$、$1.71\times10^{-7}$ m/s（仅速度有单位）。256³ 随机速度投影试验前后最大绝对散度从约 2117 降到 0.00351 每秒。未作全片 CPU 256³ 对照。

实跑目录为 `output/lotus_256_fields` 和 `output/lotus_256_1024`。RTX 5060 Laptop，4273 子步，求解和标量写盘共 243.98 秒，计时不含设备初始化，与成像并发。全片最大投影后散度为 0.0006104 每秒。逐帧读取 168 份标量，确认尺寸、时刻、有限性、非负性和计划供给。顶部 5 cm 内发射量占全域比例峰值为 0.00282%。Pyro 42 项测试通过。主片与左右对比片均完整解码出 168 帧。
