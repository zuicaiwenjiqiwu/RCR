# 双层九瓣自然火焰

[求解器](../../../engines/pyro/README.md) · [实测记录](../../../docs/research/fire_lotus/nine.md)

## 复跑

从仓库根目录执行以下 PowerShell 命令，安装引擎依赖，准备带 libx264 的 FFmpeg。可在渲染命令中通过 --ffmpeg 指定程序。使用新的输出目录。128³ 的 96 帧原始场约 9 GiB，三视角的线性 BGR 约 1.5 GiB，另需为对照、输入与编码文件预留空间。

~~~powershell
$dir = 'output/nine_replica'
$off = 'output/nine_replica_off'
python -m experiments.pyro.fire_lotus.nine $dir
python -m experiments.pyro.fire_lotus.nine $off --core 0
$env:NUMBA_NUM_THREADS = '10'
$main = python -m rcr run pyro simulate --config "$dir/nine.json"
$env:NUMBA_NUM_THREADS = '4'
$on64 = python -m rcr run pyro simulate --config "$dir/nine.json" --set resolution=64
$off64 = python -m rcr run pyro simulate --config "$off/nine.json" --set resolution=64
python -m experiments.pyro.fire_lotus.nine_metrics $off64 $on64 $main
python -m experiments.pyro.fire_lotus.nine_render $main "$dir/natural" --views bloom
python -m experiments.pyro.fire_lotus.nine_render $main "$dir/film" --views front zenith
ffmpeg -nostdin -n -framerate 24 -i "$dir/natural/bloom/%04d.png" -framerate 24 -i "$dir/film/zenith/%04d.png" -filter_complex hstack=inputs=2 -frames:v 96 -c:v libx264 -crf 14 -pix_fmt yuv420p -movflags +faststart "$dir/paired.mp4"
python -m rcr test pyro
~~~

## 随动曲面

[nine.py](nine.py) 生成同一流场内的三组样点，空间单位为米，时间单位为秒。取 $u\in[0,1]$ 从根到尖、$v\in[-1,1]$ 横跨花瓣，$b=\sin^{0.78}(\pi u)$。$E(t;l,h)=s^2(3-2s)$，其中 $s$ 为截在 $[0,1]$ 的 $(t-l)/(h-l)$。每层的开放进度称为 $a$。

| 量 | 内层 | 外层 |
|---|---|---|
| 数量 $N$、首瓣角 $\theta_0$ | 3，90° | 6，120° |
| 进度 $a$ | $E(t;0.25,1.375)$ | $E(t;1.5,2.875)$ |
| 半径 $r$ | $0.052+(0.073+0.221a)u+0.034b$ | $0.114+(0.153+0.377a)u+0.058b$ |
| 半宽 $w$ | $(0.076+0.039a)b$ | $(0.094+0.061a)b$ |
| 高度 $z$ | $0.207+0.412u-0.202au^{1.65}+0.077au^7+0.068v^2b$ | $0.125+0.47u-0.369au^{1.65}+0.10au^7+0.083v^2b$ |
| 每瓣四边形 | 56×32 | 84×46 |
| 根部偏转系数 | 0.38 | 0.24 |

$\theta=\theta_0+2\pi i/N+0.14(1-a)u$，平面位置为 $(0.8,0.8)+r\mathbf e_r(\theta)+wv\mathbf e_\theta(\theta)$。全开时内瓣尖半径 0.346、高度 0.494，外瓣尖半径 0.644、高度 0.326，内层指向交替的外层间隙。沿用[三瓣面积采样与偏转方向](triplet.md)，内外层分别归一化。

## 独立供给

莲心用 512 个等投影面积的黄金角螺旋样点。中心相对坐标为 $(x,y)$，$R^2=x^2+y^2$，$R\le0.076$。高度 $0.218+0.036(1-R^2/0.076^2)$，喷射方向为 $(-y/0.085,x/0.085,1)$ 的单位向量。该组独立供给燃料及目标动量，与两层共用燃烧、平流、浮力和投影。初始冷场无燃料。

| 组 | 注入率（归一化体积 m³/s） |
|---|---|
| 莲心 | 0.010，--core 0 时为零 |
| 内层合计 | $0.081E(t;2/24,9/24)$ |
| 外层合计 | $0.272E(t;1.375,1.875)$ |

按 24 Hz 保存源关键帧，包括起始时刻。将三组速率除以基准率 0.36 写入 group_gain，组右端为 512、5888、29072。求解器按相邻关键帧线性插值并在组内分配纹理权重。supply.csv 记录全局截断前的计划速率。3.75 秒关闭所有供给，4 秒停算。沿瓣喷速 0.76 m/s，MacCormack 限幅平流，涡量增强与引导响应率分别为每秒 6 和 4。每帧至少 10 子步，CFL 参数 0.85。

## 成像

[nine_render.py](nine_render.py) 复用[三瓣自然版](triplet.md)的发射与消光映射，图像来自同一组体积场。无附加瓣脉、莲心光核、金色轮廓或粒子。每帧使用 480×480 条正交光线、每条 256 段。保存线性 BGR 后放大到 768×768，以曝光 16、局部对比指数 0.65 和辉光 0.32 显示。颜色是艺术映射，非光谱标定。

- bloom 主镜头从 8° 转至 60°，俯角从 38° 增至 49°，视宽从 0.96 m 逐渐扩至 1.61 m，随早期火舌升高调整构图。
- front 固定 18° 俯角，侧重层次和火舌上升。
- zenith 固定垂直俯视，便于辨认各层方位与展开顺序。

[nine_metrics.py](nine_metrics.py) 对照逐帧计划供给与实际沉积，检查每组原始场的非负性和有限性。区间与测量限制见实测记录。
