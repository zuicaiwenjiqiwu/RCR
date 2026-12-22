# 三瓣火莲花

[数值模型](../../../engines/pyro/README.md) · [实测结果](../../../docs/research/fire_lotus/triplet.md)

三片花瓣共用一份源归档，单次求解得到一组燃料、热量、交错网格速度和压力冲量。燃料和热量在同一域内平流，遮挡用同一条光线中的消光积分。没有把单瓣画面旋转复制。

## 复跑

安装引擎依赖，将带 libx264 的 FFmpeg 加入 PATH，或在两个成像命令后指定 --ffmpeg 路径。以下为仓库根目录的 PowerShell 命令，每次用未占用的实验目录。运行期间保留所有原始场，按 FP64 计算，仅 128³ 一组的 72 帧体素数组约占 6.8 GiB。

~~~powershell
$dir = 'output/triplet_replica'
$off = 'output/triplet_replica_no_swirl'
python -m experiments.pyro.fire_lotus.triplet $dir
python -m experiments.pyro.fire_lotus.triplet $off --swirl 0
$env:NUMBA_NUM_THREADS = '10'
$main = python -m rcr run pyro simulate --config "$dir/triplet.json"
$env:NUMBA_NUM_THREADS = '4'
$control = python -m rcr run pyro simulate --config "$off/triplet.json" --set resolution=64
$biased = python -m rcr run pyro simulate --config "$dir/triplet.json" --set resolution=64
python -m experiments.pyro.fire_lotus.triplet_metrics $control $biased $main
python -m experiments.pyro.fire_lotus.triplet_render $main "$dir/film"
python -m experiments.pyro.fire_lotus.triplet_gold $main "$dir/film"
python -m experiments.pyro.fire_lotus.triplet_gold $main "$dir/film" --front
python -m rcr test pyro
~~~

## 几何与注入

[triplet.py](triplet.py) 使用米和秒，原点在计算域一角，$z$ 向上。$u\in[0,1]$ 从根到尖，$v\in[-1,1]$ 横跨花瓣。$s=\mathrm{clip}((t-0.22)/1.5,0,1)$，$a=s^2(3-2s)$，$b=\sin^{0.78}(\pi u)$。第 $i$ 片花瓣的平面位置为 $(0.8,0.8)+r\mathbf e_r(\theta_i)+wv\mathbf e_\theta(\theta_i)$，其中 $i=0,1,2$。

$$
\begin{aligned}
\theta_i &= \pi/2+2\pi i/3+0.20(1-a)u,\\
r &= 0.035+(0.145+0.395a)u+0.062b,\\
w &= (0.114+0.082a)b,\\
z &= 0.135+0.58u-0.39au^{1.65}+0.105au^7+0.105v^2b.
\end{aligned}
$$

每片取 $96\times60$ 个四边形的中心，面积由平均对边向量的叉积模近似，三片一起归一化。加源纹理前每片占三分之一。求解器在世界坐标中施加确定性纹理后重新全局归一化，各片瞬时注入量可不同。几何、时间、位置、权重与切向量按 24 Hz 保存，包含初始时刻。供给在 2.625 s 截止，模拟到 3 s。全域注入率 0.206 m³/s（归一化体积），沿瓣喷速 0.79 m/s。为适应 1.6 m 立方域，瓣宽、瓣长、速度及注入率均有别于单瓣实验。

相对喷射方向取

$$
\mathbf d=\operatorname{normalize}\left(
\widehat{\partial_u\mathbf X}
+\beta e^{-(R/0.145)^2}\mathbf e_\varphi
\right),
$$

其中 $R$ 为样点到竖直中心轴的距离，$\mathbf e_\varphi$ 是在实际样点处沿正方位角的单位向量。默认 $\beta=0.55$，对照取零。此项为局部运动设计。两组都有相同的几何扭转、运动源速度、MacCormack 平流、每秒 6 的涡量增强和每秒 4 的局部引导。每帧至少 10 子步，CFL 参数 0.85。

## 成像与文件

[triplet_render.py](triplet_render.py) 沿用[单瓣的发射映射和分段积分](README.md)。正交相机中心 $(0.8,0.8,0.64)$ m，每帧 480×480 条光线，每条取 256 个中点，线性 BGR 按视角保存在 film/linear。显示图放大到 768×768，采用 ember 调色，曝光 16、局部对比指数 0.65、辉光 0.32。

- blossom.mp4 使用缓动相机，方位从 11° 到 −9°，俯角从 42° 到 61°，视宽从 1.46 到 1.54 m。
- zenith.mp4 固定垂直俯视，视宽 1.54 m，适合检查间隙。
- front.mp4 采用下述金色处理。镜头从 32° 下降到 18° 俯角，视宽从 1.60 到 1.50 m，目标高度从 0.74 到 0.59 m，使用 448×448 条射线、每条 256 段。该视角的原始线性图也保存在 film/linear。
- gold.mp4 是[独立美术版](triplet_gold.py)。每片沿两条瓣缘与五条内脉采样，加入随时间传播的亮度变化、8 mm 高斯平滑和根部发光核。用模拟热量调制附加发射，并沿斜视相机的同一条光线计入原有消光。金色与辉光由后期决定，附加发光在 2.84 s 前消退。该层不参与燃烧、浮力或数值测量。

[triplet_metrics.py](triplet_metrics.py) 直接检查原始 NPZ 和运行清单。时间窗、测量区域及误差见实测记录。
