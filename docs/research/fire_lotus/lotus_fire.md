# 九瓣火莲花 · 内外层重叠开放

[普通莲花验收](lotus_shape.md) · [旧九瓣自然火焰](nine.md) · [源生成](../../../experiments/pyro/fire_lotus/lotus_fire.py) · [求解器](../../../engines/pyro/README.md)

## 从曲面到火焰

将普通莲花每个顶点统一缩放为 $0.644/1.308$ 倍，平移到 $(0.8,0.8,0.125)$ m。保留宽度、卷曲、瓣尖偏转以及内外层的相对位置。每瓣 $72\times48$ 个四边形按面积分配源强，连同莲心共 31616 个样点。源关键帧间线性插值。外层 0.45–4 秒展开，瓣尖径向行程达到 70% 时内层启动，约为 2.30 秒，6 秒全开。普通预演的首帧取 0 秒，火焰首帧为冷启动后的 $1/24$ 秒。

莲心持续供料 0.010。外层从 0 到 0.45 秒平滑升至 0.272 的 35%，随后按外层形变参数从 35% 增至 100%。内层以启动时刻为中心，在前后各 0.35 秒的区间平滑升至 0.081。单位为归一化体积 m³/s。两层预燃使花瓣在展开时已有火焰。全开后保留一秒持续燃烧。源面只用于供料与速度引导，画面没有叠加实体花瓣、描边或发光核。

沿用原来的 MacCormack 限幅平流、涡量增强、引导、喷速以及自然版发射、消光和调色。CPU FP64，网格 $80^3$，格距 2 cm，每帧至少 10 子步。两路正交视角各用 $320^2$ 条射线，每条 176 段，曝光 16，输出 480×480。主镜头俯角由 38° 增至 49°，方位由 8° 转至 60°，视宽随外层展开由 1.26 m 增至 1.80 m。固定俯视宽 1.82 m。低网格分辨率会模糊瓣间细缝，发光轮廓还受热气上升和视线积分影响。

另提供 28° 固定俯角的 front 镜头，方位角 4°，视宽 1.76 m。三种视角共享同一次模拟。

## PowerShell 复跑

在仓库根目录执行，使用新的输出路径。FFmpeg 可替换为本地安装路径。

~~~powershell
$dir = 'output/lotus_fire_replica'
$ff = 'runtime/ffmpeg-btbn/ffmpeg-master-latest-win64-gpl/bin/ffmpeg.exe'
python -m experiments.pyro.fire_lotus.lotus_fire $dir
$env:NUMBA_NUM_THREADS = '8'
$run = python -m rcr run pyro simulate --config "$dir/nine.json"
$env:NUMBA_NUM_THREADS = '4'
python -m experiments.pyro.fire_lotus.nine_render $run "$dir/natural" --lotus --pixels 320 --steps 176 --views bloom zenith --ffmpeg $ff
python -m experiments.pyro.fire_lotus.nine_render $run "$dir/fixed" --lotus --pixels 320 --steps 176 --views front --ffmpeg $ff
& $ff -nostdin -n -framerate 24 -i "$dir/natural/bloom/%04d.png" -framerate 24 -i "$dir/natural/zenith/%04d.png" -filter_complex hstack=inputs=2 -frames:v 168 -c:v libx264 -crf 14 -pix_fmt yuv420p -movflags +faststart "$dir/natural/paired.mp4"
python -m rcr test pyro
~~~

## 本机检查

运行目录 `output/engines/pyro/20261222-162158_nine_df956665`，视频位于 `output/lotus_fire_overlap`。求解与成像并发，求解任务耗时 203.17 秒，共 1680 子步。168 帧原始场均有限，燃料、热量和发射量非负，最大投影后散度 $8.88\times10^{-14}\,\mathrm{s}^{-1}$。逐帧供给与关键帧梯形积分的绝对误差均在 $10^{-12}$ m³ 内。累计供给 1.93986 m³。Pyro 测试 30 项通过，四个视频均完成全片解码。全开时外瓣轮廓可见，内瓣与莲心部分融合。本轮未做网格收敛对照。

## 花瓣分离的艺术预演

[后期脚本](../../../experiments/pyro/fire_lotus/lotus_art.py)读取上述 natural/linear 的两路线性图像。原流场、九瓣曲面、相机和时刻保持不变。按像素选择最近的三角面，插值得到瓣号与曲面坐标。利用边界附近的覆盖率压暗瓣间接缝，沿瓣缘添加断续亮带。固定种子 481 的连续噪声沿曲面运动，屏幕空间热扰动使边缘轻微起伏。外层橙红，内层金黄。

沿花轴高 0.312 m 的投影点添加白金色火舌，周围衰减背景亮度。该效果在 3.55–4.85 秒渐显，模拟中的莲心全程供料。此层按视角单独合成，未计算逐点遮挡或真实辐射。后期只能改善视觉分离，原流场中热气仍会混合。

~~~powershell
$art = 'output/lotus_rims_replica'
python -m experiments.pyro.fire_lotus.lotus_art "$dir/natural" $art --ffmpeg $ff
& $ff -nostdin -n -framerate 24 -i "$dir/natural/bloom/%04d.png" -framerate 24 -i "$art/bloom/%04d.png" -filter_complex hstack=inputs=2 -frames:v 168 -c:v libx264 -crf 14 -pix_fmt yuv420p -movflags +faststart "$art/comparison.mp4"
~~~

## 无描边的白热火焰预演

参考用户提供的两张火莲花截图，提取橙红根部、大片黄白色高光和向外逸散的火舌。截图仅作视觉参考。沿用同一组自然火焰线性帧、三维曲面、相机与时间轴。启用 `--incandescent` 后跳过旧版的金线和窄暗缝。高光随瓣面纵向坐标和火焰纹理变化，内瓣后方的外层火光作宽范围衰减，莲心保留一小簇橙红火焰。火舌延伸、层间阴影与辉光在图像空间合成，颜色不代表物理温度。

~~~powershell
$hot = 'output/lotus_incandescent_replica'
python -m experiments.pyro.fire_lotus.lotus_art "$dir/natural" $hot --incandescent --ffmpeg $ff
& $ff -nostdin -n -framerate 24 -i "$art/bloom/%04d.png" -framerate 24 -i "$hot/bloom/%04d.png" -filter_complex hstack=inputs=2 -frames:v 168 -c:v libx264 -crf 14 -pix_fmt yuv420p -movflags +faststart "$hot/comparison.mp4"
~~~
