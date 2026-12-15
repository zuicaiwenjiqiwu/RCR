# T08 / T10 · 《越过视界》镜头、HUD 与音轨

## 物理状态与分层

先按 [T07 说明](cockpit.md) 烘焙前窗、左右侧窗的观察舱。合成入口为 `productions.beyond_the_horizon.composition.film.composite(sky, state, cabin=atlas, panorama=pano, layers=path)`，返回 RGB uint8。直接传入真实视角的 H×W×3 线性浮点天球图；不能把低像素照明环境图的放大结果冒充高分辨率定向追迹。光照全景是同一世界线时刻、转头前的全景，u=0.5 朝前，0.75 向右，顶端向上。图集以固定视点烘焙，偏航向右为正、俯仰向上为正。超出 ±45° 垂直图集覆盖会报错。不同眼位、结构变形须重烘焙。

打开 `--layers` 后，帧目录下保留：

| 文件 | 含义 |
| --- | --- |
| sky.exr | 输入线性辐射，未经电影调色；draft 若指定缩放，为插值后图，原始定向光线在 perspective/ |
| cabin.exr | Cycles 舱体预乘 RGBA、常亮灯和窗框 |
| glass.exr / glass.png | 独立涂层散射近似及其显示图；无折射、无第二次透镜畸变 |
| lighting.exr | 由全景三方向入射光求出的舱内附加照明近似 |
| hud.png | 固定于视场、无不透明底板的导航字符 |
| graded.png | 背景、涂层、舱体和照明合成，含高光泛散、色调曲线和片尾渐隐，不含字幕 |
| credits.png | 单独的片尾文字层，中文字体由 RCR_FONT_SERIF 或 RCR_FONT_SANS 指定 |

`blue_grade`（0 至 1，默认 .35）、`bloom`、`glass` 和 `exposure_ev` 是合成参数，不修改天球辐射数据。光环不取视界位置，也不绘制虚构的轮廓。用 `hud=False` 同时关掉文字及片尾，`cabin=False` 关闭舱体及涂层；科学分析请直接读未调色 EXR，不要测量电影像素。

## AR 与声场

~~~bash
python -m productions.beyond_the_horizon.composition.hud output/beyond/states/0312.json output/nav.png --width 960
python -c "from productions.beyond_the_horizon.composition.film import audio; audio('output/cabin.wav')"
RCR_TEST_CELL=output/phase02/cockpit python -m unittest discover -s tests -t . -p 'test_horizon_film.py'
python -m unittest discover -s tests -t . -p 'test_horizon_hud.py'
~~~

屏幕时间 `time_s` 仅控制文字淡入及镜头。HUD 显示世界线求解器给出的 `proper_time_s` 和 `time_to_horizon_s`（均为固有秒，播放速度可变）、`radius`（单位 M，非剩余距离）、`tidal_gradient_s2`（s⁻²）、`frequency_shift`（相对于舱体朝后的参考光线，若未命中天球则省略），不把缺失的物理量补成 0。`horizon_status` 来自已知导航模型，不是局部探测到的发光屏障。自由下落、关闭推进器是本片的任务设定，不代表实测舱内数据。

音轨是程序合成的低频风机、关机尾声、仪表提示和缓慢和声，不依赖旧片音乐。临近穿越时和声减弱，没有来自真空的撞击声。默认 48 kHz、双声道、16-bit PCM，整段 45 秒，各通道 2,160,000 个采样，后段逐步静音。片尾文字为「事件视界不是时空的终点，而是归途的终点。」无法加载中文字体时显示英文意译。

## 集成检查记录

首次测试用 Blender 4.5.17 CPU、2048×512 图集、4 spp；正视和左右 64° 均观察到前景与透明视野，改变同一环境光图的亮度会改变附加光照。6 项测试包括实际图集透光与照明、方向符号、HUD 确定性、独立图层线性数据、无效输入与 PCM。45 秒原始音轨实测采样峰值约 −13.05 dBFS，RMS 约 −25.59 dBFS，不是最终 AAC 的真峰值或响度测量。

集成时曾用 PoCL CPU FP64 通过 `python -m productions.beyond_the_horizon.render --mode single --frame 228 --profile preview --backend opencl --layers --output output/side` 检查 36、228、312 帧（112°；480×270 直接追迹、256×128 全景）。三帧合计 487,107 条光线，数值失败与步数超限计数均为 0；第 312 帧重跑命中缓存。视界附近前窗暗、侧窗仍可见星空；检测到测试天球点列较规则，这是源模型质量问题，非 HUD 产生。这里不是主机 NVIDIA 硬件验证，也不代表 1080p 已实渲或视觉验收已完成。若更新光源、轨迹或材质，请在新目录重做这些检查。
