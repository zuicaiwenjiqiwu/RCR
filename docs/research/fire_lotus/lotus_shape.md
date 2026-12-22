# 普通莲花开合 · 九瓣形态验收

本轮仅检查普通花瓣。使用独立的[参数曲面](../../../experiments/pyro/fire_lotus/lotus_shape.py)和[Blender 预演](../../../experiments/pyro/fire_lotus/lotus_preview.py)。验收后，另建[九瓣自然火焰预演](lotus_fire.md)复用此曲面和时间轴，原九瓣火焰基准保留。

## 观察依据与取舍

[藤原宫迹的实拍延时和分时照片](https://milpootabi.com/lotus_timelapse2021/)中，第一组 5:17、6:07、6:56 的照片呈现由水滴形花苞到外瓣舒展、中心仍有包裹的变化。另一组 5:02 至 7:00 的照片中，较低的外瓣逐渐放平，花心渐渐露出。抽看了[同页 32.9 秒延时](https://milpootabi.com/wp-content/uploads/2021/07/0ebf1490e3c11ec7aa341dc63298df5b.mp4)的 12 个时刻。仅参考形态，未将摄影素材用于画面。

本片保留六外三内的简化结构。淡粉瓣尖、浅色瓣腹、花托、雄蕊和花茎供识别姿态。造型采用无量纲坐标。开合为参数化动画，没有模拟生长、组织弹性和接触力。相机与光照固定，左侧斜上方 28°，右侧垂直俯视。

| 时间（秒） | 动作 |
|---|---|
| 0–0.45 | 保持花苞 |
| 0.45–2.30 | 外六瓣由包裹状态向外翻，内瓣保持闭合 |
| 2.30–4.00 | 外六瓣继续舒展，内三瓣逐渐松开 |
| 4.00–6.00 | 外瓣保持全开，内三瓣继续打开 |
| 6.00–7.00 | 保持全开 |

以外瓣尖端到花轴的距离 $R(t)$ 定义展开比例 $p(t)=[R(t)-R(0)]/[R(4)-R(0)]$。六片外瓣的尖端半径相同。用 48 次二分迭代求解 $p(t)=0.70$，得到内瓣启动时间约 2.30047 秒，内外瓣同时运动约 1.70 秒。两层各自缓入缓出，同层同步。70% 是本次动画的设计值，真实莲花的多日开闭过程没有按比例复现。

保留旧版 `output/lotus_shape/lotus.mp4` 作对照，旧版外瓣在 3.23 秒开完，内瓣在 3.55 秒启动。新版只调整时间曲线，保持花形、材质、相机和总时长。运行 `python -m rcr test pyro` 可检查启动比例、运动区间和两端姿态。

## 几何检查

每瓣由 $73\times49$ 个顶点采样，$u\in[0,1]$ 指向尖端，$v\in[-1,1]$ 跨越瓣宽。沿轴进度 $f=a+0.62a(1-a)(u-0.42)$，其中 $a=s^2(3-2s)$，$s$ 为各层归一化时间截到 $[0,1]$ 的值。这样尖端较早松开。横截面沿圆弧包裹，逐渐放宽并保持浅凹。边缘高度偏移使相邻瓣依次搭接。

以全开曲面两侧同一 $u$ 处的最大直线距离为宽，以 $v=0$ 的折线弧长为长。逐瓣计算比值后取均值。[上一版](../../../experiments/pyro/fire_lotus/nine.py)外六瓣 0.534、内三瓣 0.547，本次分别为 0.775、0.689。该数值用于版本间相对比较，未通过照片测量实物尺寸。

使用 Blender BVH 在 168 个输出时刻逐一检查 36 对花瓣，共 6048 组，未检测到不同花瓣网格的三角面相交。检查仅覆盖离散时刻的零厚度花瓣，不涉及雄蕊、茎和帧间连续碰撞。

## 复跑

在仓库根目录使用 PowerShell。这里使用本机已有的 Blender 4.5.17 LTS 与 FFmpeg。显式指定 OptiX，缺少设备时可自行改用 CPU。输出目录需不存在。

~~~powershell
$blender = 'runtime/blender-4.5.17-windows-x64/blender.exe'
$ffmpeg = 'runtime/ffmpeg-btbn/ffmpeg-master-latest-win64-gpl/bin/ffmpeg.exe'
$script = 'experiments/pyro/fire_lotus/lotus_preview.py'
$dest = 'output/lotus_overlap_replica'
& $blender -b -t 10 --factory-startup --python-exit-code 1 -P $script -- --check
& $blender -b -t 10 --factory-startup --python-exit-code 1 -P $script -- "$dest/frames" --device OPTIX --samples 16
& $ffmpeg -nostdin -n -framerate 24 -i "$dest/frames/%04d.png" -frames:v 168 -c:v libx264 -crf 15 -pix_fmt yuv420p -movflags +faststart "$dest/lotus.mp4"
~~~

本机使用 RTX 5060 Laptop GPU，Cycles、16 samples、固定种子 481、AgX、去噪。`output/lotus_overlap/lotus.mp4` 为 1024×448 并排版，每个视角 512×448。文件 side.mp4 与 top.mp4 是分别从原始帧取左半和右半的独立视频。comparison.mp4 同步展示斜视机位，左旧右新。
