# 火莲花 · 单瓣、三瓣与双层九瓣实验

[九瓣分层绽放与莲心供给](nine.md) · [九瓣实测记录](../../../docs/research/fire_lotus/nine.md)

[四层三十瓣白热火焰预演](../../../docs/research/fire_lotus/lotus_layers.md)

[三瓣几何、共享流场与成像](triplet.md) · [三瓣验证记录](../../../docs/research/fire_lotus/triplet.md)

## E01 / E02 单瓣实验

从仓库根目录运行。安装[求解器依赖](../../../engines/pyro/README.md)，视频另需带 libx264 的 FFmpeg，可由 PATH 或 render 的 --ffmpeg 指定。每次使用新的实验目录。下面是 PowerShell 示例。

~~~powershell
$folder = "output/lotus_replica"
python -m experiments.pyro.fire_lotus.geometry $folder
$control = python -m rcr run pyro simulate --config "$folder/control.json"
$jet = python -m rcr run pyro simulate --config "$folder/jet.json"
python -m experiments.pyro.fire_lotus.measure $folder $control $jet
python -m experiments.pyro.fire_lotus.render $folder $control $jet "$folder/preview"
~~~

## E01

$u\in[0,1]$ 沿瓣，$v\in[-1,1]$ 横跨花瓣。令 $s=\mathrm{clip}((t-0.25)/1.65,0,1)$，$a=s^2(3-2s)$，$b=\sin^{0.72}(\pi u)$。位置以米计。

$$
\begin{aligned}
x&=0.28+(0.19+0.78a)u+0.07\sin(\pi u),\\
y&=0.8+(0.23+0.13a)bv,\\
z&=0.16+0.97u-0.64au^{1.65}+0.16bv^2+0.07au^8 .
\end{aligned}
$$

采用 $65\times41$ 顶点，每个四边形以四角均值为样点，平均对边向量叉积模近似面积。geometry.npz 保存 73 个时刻的网格与中间两层格心的沉积和，geometry.csv 记录瓣尖、面积、权重损失及质心偏差。geometry.mp4 右侧金线为中线，蓝色为未加纹理的沉积切片。source.npz 保存供两组共用的 2560 个随动样点及方向、权重。

## E02

相同的移动发射源，仅改变相对喷速。默认 72 帧、24 fps，在 2.375 秒关源。每次运行目录由 RCR 打印。measure 逐帧检查原始场，并对第 46 至 57 帧（从 1 开始计数）在曲面样点插值 MAC 速度，计算面积加权切向速度。发射质心使用原始发射量。

comparison.mp4 为固定斜视对照，side.mp4 沿 $+y$ 看，front.mp4 沿 $-x$ 看。flame.mp4 为喷射组斜视。斜视正交相机视宽 1.72 m，144×144 条光线，每条 96 段，三次插值负值截零。正侧视图按原格心积分。所有画面使用相同的艺术映射，区别于原始数值。

- 设 $q=\mathrm{clip}((H-0.06)/1.85,0,1)$，线性 RGB 比例为 $(1,0.055+0.59q^{1.6},0.004+0.19q^3)$。
- 原始 $j$ 乘 $0.25+2e^{-((H-0.63)/0.19)^2}+1.7e^{-((F-0.45)/0.14)^2}$，突出中间浓度。消光系数为 $2.8H$ 每米，逐段解析积分，无散射。linear_bgr 文件保存喷射组斜视积分后的线性 BGR。
- 显示时三次插值放大，叠加 0.18 倍高斯辉光，曝光系数 21，映射 $(1-e^{-21L})^{0.55}$ 后混入暗底色。视频使用 H.264，逐帧解码核对帧数、尺寸和帧率。

[本轮结果与局限](../../../docs/research/fire_lotus/E01_E02.md)

## 单瓣细化与局部引导

使用上面生成的 $folder 和原 E02 喷射组 $jet。下面的 PowerShell 命令从仓库根目录执行，要求 FFmpeg 位于 PATH。渲染脚本也可用 --ffmpeg 指定程序路径。本轮沿用 2560 个面积样点，未改变物理源曲面或喷射速度。

~~~powershell
$env:NUMBA_NUM_THREADS = '4'
$mc = python -m rcr run pyro simulate --config "$folder/jet.json" --set advection=maccormack
$vort = python -m rcr run pyro simulate --config "$folder/jet.json" --set advection=maccormack --set confinement=6.0
$guided = python -m rcr run pyro simulate --config "$folder/jet.json" --set advection=maccormack --set confinement=6.0 --set guidance=4.0
$fineTime = python -m rcr run pyro simulate --config "$folder/jet.json" --set advection=maccormack --set confinement=6.0 --set guidance=4.0 --set substeps=24
$env:NUMBA_NUM_THREADS = '10'
$fine = python -m rcr run pyro simulate --config "$folder/jet.json" --set advection=maccormack --set confinement=6.0 --set guidance=4.0 --set resolution=128
python -m experiments.pyro.fire_lotus.detail_metrics "$folder/source.npz" $jet $mc $vort $guided $fineTime $fine
$env:NUMBA_NUM_THREADS = '4'
python -m experiments.pyro.fire_lotus.detail_render "$folder/detail" $jet $mc $vort $guided $fine
python -m experiments.pyro.fire_lotus.ember_grade "$folder/detail" "$folder/detail/ember"
~~~

detail_render 读取五组同时间轴结果。comparison 为同曝光斜视，flame 为右侧单独画面。controls 四格依次为 E02、MacCormack、叠加涡量增强、继续叠加局部引导。斜视沿用原相机和发射映射，每条射线在 2.8 m 区间取 256 个中点，三线性采样热量和映射后的发射量，按段积分。对照主画面两组均为 480×480 条射线，双三次插值至 640×640，负值截零。四格中原版取主画面缩小，其余各 320×320 条射线。线性 BGR 图存于 linear。显示采用 0.09 倍辉光，曝光 10 和软高光曲线 $(x/(1+x))^{0.55}$。不应与早期 E02 视频按显示亮度直接比较。

ember_grade 单独从 linear 输出暖色预览，默认曝光 14，局部对比度指数 0.7，辉光 0.25。色彩、锐度、暗底和辉光全部属于后期。它们不参与数值诊断。所有视频均在编码后逐帧检查。见[单瓣细化报告](../../../docs/research/fire_lotus/single_petal_detail.md)。
