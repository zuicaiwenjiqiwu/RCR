# M05–M07 · 成像与验证

## 复现

在项目根目录执行，Node.js 22.2+。渲染器使用本地 engines/kerr/vendor/kerr.js 和 Node 内置模块。PNG 与 PFM 输出无需第三方依赖。

~~~powershell
node --test tests/engines/kerr/*.test.js
node engines/kerr/cli/cli.js engines/kerr/examples/flyby.json output/flyby.json
node engines/kerr/cli/render.js output/flyby.json output/flyby engines/kerr/examples/preview.json 0 143
node engines/kerr/cli/cli.js engines/kerr/examples/inclined.json output/inclined.json
node engines/kerr/cli/render.js output/inclined.json output/inclined engines/kerr/examples/cinema.json 0 143
node engines/kerr/cli/render.js output/inclined.json output/still engines/kerr/examples/still.json 48
node engines/kerr/cli/quality.js
~~~

帧范围含首尾。省略尾帧只算一帧。每个工作线程独立处理一帧，最多 8 个线程。输出目录内同编号文件会覆盖，若改变镜头长度请使用新目录。stats 文件列出实际采样、细分像素、各终点、重试与失败计数。失败光线显示为品红，CLI 设置非零退出码。渲染高分辨率序列时要预留多帧的内存和磁盘空间。

可选的 MP4 封装可用支持 image2、PNG 和 libx264 的完整版 FFmpeg。随附两份预览使用 OpenCV 写 VP9 后转 H.264，视频经过有损编码，按下列命令直接从 PNG 编码可减少一次损失。

~~~powershell
ffmpeg -framerate 24 -i output/inclined/%04d.png -frames:v 144 -c:v libx264 -crf 15 -pix_fmt yuv420p -movflags +faststart output/inclined.mp4
ffmpeg -framerate 24 -i output/flyby/%04d.png -frames:v 144 -c:v libx264 -crf 15 -pix_fmt yuv420p -movflags +faststart output/flyby.mp4
~~~

| 配置 | 画幅 | 空间细分 | 时间采样 | 积分步长参数 | 盘外缘 |
|---|---|---|---|---|---|
| preview | 320×180 | 2×2 | 2 | 0.12 | 9.6 M |
| cinema | 480×270 | 2×2 | 2 | 0.115 | 16 M |
| still | 1280×720 | 4×4 | 1 | 0.055 | 16 M |

原 flyby 轨迹位于赤道面，盘面侧向投影退化，主要看到弯曲光线形成的盘像。较大的局部方位速度导致像差，部分画面裁掉阴影右缘。inclined 使用独立初值和关键帧，视点从盘面上方逐渐接近赤道。两组示例均为人为选取的观测条件。

## M05 · engines/kerr/src/physics/lens.js

createLens(frame,options) 返回接收局域单位方向的追迹函数。使用 M02 的 Carter 初值与九维 Mino 时间方程，复用积分缓冲区。求解静态辐射场时略去时间和仿射参数。取 $u=1/r$，以 RK4 追踪到以下事件。

- sky 表示 $u=0$，返回单位方向 dir。用末步局部重积分修正过零位置。
- disk 是最早落在指定半径区间内的赤道交点，返回 r 和 psi。空洞内穿越赤道的光线继续传播。共面光线按薄盘径向边界处理。
- shadow 表示到达 $r_+ +10^{-5}$ 的捕获近似。
- error 表示超过步数、非有限值或终点约束误差过大。渲染器将步长减半重试一次。error 为零无法排除临界曲线附近的离散分类误差。

可以用 createLens 单独提取透镜映射。默认关闭盘，指定 disk.outer 开启不透明、零厚度赤道盘。inner 默认为正方位角方向的 ISCO。实现假定相机不在发光介质内。当前未求动态发射时刻、盘内吸收、散射和偏振。

## M06 · engines/kerr/src/rendering/beam.js 与 engines/kerr/src/rendering/render.js

对像素中心及其邻点在源球上的方向取球面对数映射，估计方向导数 $J$。footprint 返回 $J^\mathsf{T}J$、奇异值及屏幕主轴角。邻域终点改变、亮度跳变、角跨度过大或强各向异性会触发细分。level 取 0、1、2。高风险像素的中心样本被 4 或 16 个子样本均值替代。星空使用子格长轴估计滤波尺度。该算法以邻光线差分近似光束，未积分 Jacobi 方程。阈值为经验值，细于中心网格的亮线可能漏采。

temporal 指定快门内分层采样数，曝光区间在剪辑边界截断。静止实体插值坐标时间，运动实体从前一采样点沿测地线重新积分，姿态用 SLERP。对线性 RGB 求均值后采用中心帧曝光补偿。只适用于 M04 当前支持的两类运动。

## M07 · engines/kerr/src/radiation/radiation.js

过去向光线满足 $k\cdot u_{\rm obs}=1$，$E=-k_T$，$L=k_\psi$。正方位角圆轨道角速度为 $\Omega=(r^{3/2}+a)^{-1}$。频移和真空比强度满足

$$
g=\frac{1}{u^T_{\rm em}(-E+\Omega L)},\qquad
I_{\nu,\rm obs}(\nu)=g^3 I_{\nu,\rm em}(\nu/g).
$$

频率积分后才使用 $g^4$。黑体直接取 $T_{\rm obs}=gT_{\rm em}$。温度按牛顿零力矩近似 $T^4\propto r^{-3}(1-\sqrt{r_{\rm in}/r})$，temperature 指发射峰值温度（K）。纹理、边缘过渡、gain 及程序星空是艺术参数。示例没有按黑洞质量和吸积率标定，也没有求解相对论流体。默认天空是固定的程序背景，API 可传 sky(dir,g,span) 返回线性 RGB。

380–780 nm 内每 2 nm 对 Planck 谱和近似 CIE 配色函数积分，670 nm 之后使用简化长波尾。以 6500 K 黑体的 Y 归一，裁去负通道。linear=true 额外保存自底向上的 PFM 浮点 RGB，保留大于 1 的值。PNG 使用曝光补偿、逐通道 Reinhard 和 sRGB 编码。

参考 [真空辐射传输](https://academic.oup.com/mnras/article/464/4/4567/2562611)、[Wyman 等配色函数拟合](https://jcgt.org/published/0002/02/01/) 和 [CIE 1931 标准观察者](https://cie.co.at/datatable/cie-1931-colour-matching-functions-2-degree-observer)。

## 回归与采样成本

静止 Schwarzschild 观察者在 $r=10M$ 的阴影角半径满足 $\sin\alpha=3\sqrt{3}\sqrt{1-2/r}/r$。二分 32 次定位分类边界。步长参数取 0.15、0.075、0.035 时，绝对角误差依次约为 $4.27\times10^{-7}$、$2.72\times10^{-8}$、$1.24\times10^{-9}$ rad。测试见 test/render.test.js。

engines/kerr/cli/quality.js 选取 inclined 第 46–50 帧，96×54，统一积分步长参数 0.075。参考图在 384×216 上每像素取四个快门时刻后以 4×4 像素平均降采样。对线性亮度使用 $Y/(1+Y)$，记同位置与参考图之差为 $e_t$，统计平均绝对误差和 $\mathrm{mean}|e_t-e_{t-1}|$。

| 设置 | 样本总数 | 平均绝对误差 | 帧间变化误差 |
|---|---:|---:|---:|
| 中心单次 | 25,920 | 0.003467 | 0.002512 |
| 自适应 2×2，两个时刻 | 182,732 | 0.001715 | 0.001422 |
| 自适应 4×4，两个时刻 | 575,408 | 0.000663 | 0.000780 |

这里同时改变空间和时间采样。参考图为有限采样，结果只衡量此片段与参考值的差距，不代表全片闪烁消失。
