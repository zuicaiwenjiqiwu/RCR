# T07 · 多窗观测舱

`assets/spacecraft/observation_cell.py` 是可编辑的程序化 Blender 资产源；本仓库不存放可再生的照明缓存。坐标为米制，X 右、Y 前、Z 上，驾驶员双眼中点为原点。和上一部保持相同的钛合金压圈、暗色密封、陶瓷舱壁和琥珀灯；没有实体仪表盘。前窗和两侧观察窗分别建模，带独立结构柱、维护盖、座椅和阅读灯。

在仓库根目录运行（环境要求 Blender 4.5、Python + NumPy、可读取 OpenEXR 的 OpenCV）。此命令生成可编辑 .blend 和四张等距柱状线性 EXR 预计算图层。每个方向的可见范围为水平 360°、垂直 ±45°，不是外部的全天球。

~~~bash
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -t 4 \
  -P assets/spacecraft/observation_cell.py -- --output output/cell \
  --width 2048 --samples 4 --save-blend
~~~

生产管线宜调用以下命令，自动比对源脚本、宽度、采样数、设备类型和各文件 SHA-256，首次生成、下次复用。按单写者原则在分配帧任务前准备好缓存，不要并发写同一图集。

~~~bash
python -m productions.beyond_the_horizon.composition.cockpit --output output/phase02/cockpit \
  --width 2048 --samples 4 --threads 4
~~~

**方法与限制。** 位置固定，镜头只有偏航与俯仰，故可直接重投影 Cycles 的角度图集而不做帧间插值。若相机发生平移、座舱形变或观察方向超出图集，须重建对应视点。底图含舱内常亮灯；三次附加渲染分别求三个舷窗入射面积灯的传递响应。窗口方向的入射 RGB 从同一时刻的未转头全景光场作立体角加权，并用有界增益重照明；这是一种低阶近似而非逐像素环境镜面反射积分。没有全景时使用直视图平均值（仅限调试）。薄玻璃不作几何折射；独立光学涂层由合成模块处理。源模型无外链。图集建议 480p 宽预览用 2048×512，960 宽用 4096×1024，正式版按目标像素密度检查边缘清晰度。使用 RCR_DEVICE=CPU、CUDA 或 OPTIX；不会在请求 GPU 失败后偷偷改用 CPU。

## 可选：单片全景舱罩

默认 `--cabin three-port` 仍使用三窗舱体。`--cabin panoramic` 切换到
`assets/spacecraft/panoramic_canopy.py`：一整片连续透明舱罩、上下两圈弯曲钛合金压边、
密封槽及两组琥珀色灯。无竖向分隔和仪表盘。眼点、视场角、转头曲线、外部光线追踪、
HUD 和配乐均保持原配置。三路照明在这里代表三个入射方向，不再对应三个独立窗口。
玻璃厚度用于资产建模，光学近似为直通加合成涂层，不模拟折射或镜面多次反射。

~~~bash
# 生成可编辑的 panoramic_canopy.blend 和四张照明图；正常渲染无需先手工运行。
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -t 4 \
  -P assets/spacecraft/panoramic_canopy.py -- --output output/canopy-source \
  --width 2048 --samples 4 --save-blend

# 新项目：先看原生 960×540 的第 72 帧，再低成本预览全部 45 秒。
python -m productions.beyond_the_horizon.render --profile test --mode single --frame 72 --cabin panoramic \
  --output output/canopy-test --layers
python -m productions.beyond_the_horizon.render --profile draft --mode full --cabin panoramic --output output/canopy-draft

# 已有完整草稿的另一种做法（Bash）：只复制物理缓存，避免覆盖原剪辑。
# 下例假设旧缓存为 OpenCL GPU、fp64；须沿用原 backend、precision、设备和配置。
old=output/previous-draft
new=output/canopy-recut
mkdir "$new" && cp -a "$old"/{production_config.json,states,diagnostics,panorama,perspective} "$new"/ &&
  python -m productions.beyond_the_horizon.render --profile draft --backend opencl --precision fp64 \
    --stage composite --mode full --cabin panoramic --output "$new"

# 烘焙后检查实际遮挡；提交 Slurm 时也可指定 RCR_CABIN=panoramic。
RCR_TEST_CANOPY=output/canopy-draft/cockpit python -m unittest discover -s tests -t . -p test_horizon_canopy.py
RCR_DRY_RUN=1 RCR_CABIN=panoramic RCR_PROFILE=test RCR_OUTPUT=output/canopy-slurm \
  bash deploy/slurm/beyond_the_horizon/submit.sh single 72
~~~

`draft` 的逐帧物理透视图为 240×135，合成输出 480×270、12 fps，主要检查构图和运动。
在 2048×512 图集、水平视场角 112°、俯仰 +2° 下，以舱体 alpha < 0.05 为净开口，
正视约 86%，左右各转 64° 时约 77%，三种视向的水平中线均全宽贯通。
切换设计会重新生成舱体缓存和合成帧；同一目录中不要混用不同设计同时写入。

### 固定眼点检查转头时的窗沿

原压圈的前弧和侧弧在约 60° 处过渡过快，转头时两条边同时向中央收紧。
现在整个圆周用同一个正弦平方轮廓生成上下压圈和玻璃边线，不依赖当前相机姿态。
广角投影仍有自然弧度；没有用屏幕遮罩修形。

固定旧草稿第 213 帧（17.75 秒、偏航 −57.375°、俯仰 +2.689453125°），
复用同一组天空和照明光场，仅替换舱体图集。480×270 画面中最窄处的净开口
由 114 增至 150 像素，净面积由 69.3% 增至 77.4%。为检查局部急弯，
将每列透明度之和记为 H(x)，在 140 ≤ x < 300 的范围计算
|H(x−20) + H(x+20) − 2H(x)|，峰值由 14.26 降至 4.49 像素。
此指标只比较同一分辨率和视向下的轮廓，不能用来比较不同运镜版本的同一帧号。

### 侧窗开口再加一档

增量是连续的 `0.055 sin⁴(θ)`，以上、下压圈的当地半径为单位。
正前方的顶点保持原高；转向两侧时，上缘抬起、下缘降低。视向、焦距、HUD 与窗外图层不变。
检视点采用自然转头版第 208 帧（17.33 秒，约 −65.14° 偏航、+3.08° 俯仰）。
以窗框不透明度低于 0.05 计，该帧标注附近的上缘由第 74 行移至第 66 行，下缘由第 218 行移至第 226 行；最窄净开口从 145 像素增至 161 像素。正视时仍看得到薄窗沿。

## 可选：球形观察罩

`--cabin spherical` 使用 `assets/spacecraft/spherical_canopy.py`。球心位于眼点后方
0.315 m，外半径 2.30 m，内半径 2.288 m。内外表面各按经向 360 段、
纬向 60 段离散，玻璃从南纬 29.5° 连续延伸到北纬 29.5°，两端用环形端面封口。
上下两圈深色压环与玻璃共用球心，嵌有细金属饰线和少量琥珀色定位灯。
眼点不随球心移动，转头时压圈的位置变化来自透视投影。这里比较的是几何轮廓：
玻璃仍然直通，沿用原有涂层和三方向照明近似，不模拟额外折射或在天空中另画亮环。

~~~bash
# 可选：从源脚本导出可编辑模型，核对 Blender 顶点的径向误差。
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -t 4 \
  -P assets/spacecraft/spherical_canopy.py -- --output output/globe-source \
  --width 2048 --samples 4 --save-blend

# 从零开始，按自然转头轨迹试左转帧。用 --mode full 替换 --mode single --frame 208 可渲染全片。
python -m productions.beyond_the_horizon.render --config productions/beyond_the_horizon/configs/natural_gaze.json \
  --profile draft --mode single --frame 208 --cabin spherical --output output/spherical
RCR_TEST_SPHERE=output/spherical/cockpit python -m unittest discover -s tests -t . -p test_horizon_spherical.py
~~~

若用既有缓存做同帧对照，请用上面的复制步骤，沿用原始配置文件、后端和精度，
再传入 `--stage composite --cabin spherical`。Slurm 可用 `RCR_CABIN=spherical`
指定球罩；它只决定舱体，不自动修改镜头。默认仍为 `three-port`，长窗版为 `panoramic`。
