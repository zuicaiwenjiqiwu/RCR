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
python -m cinematic.beyond_the_horizon.cockpit --output output/phase02/cockpit \
  --width 2048 --samples 4 --threads 4
~~~

**方法与限制。** 位置固定，镜头只有偏航与俯仰，故可直接重投影 Cycles 的角度图集而不做帧间插值。若相机发生平移、座舱形变或观察方向超出图集，须重建对应视点。底图含舱内常亮灯；三次附加渲染分别求三个舷窗入射面积灯的传递响应。窗口方向的入射 RGB 从同一时刻的未转头全景光场作立体角加权，并用有界增益重照明；这是一种低阶近似而非逐像素环境镜面反射积分。没有全景时使用直视图平均值（仅限调试）。薄玻璃不作几何折射；独立光学涂层由合成模块处理。源模型无外链。图集建议 480p 宽预览用 2048×512，960 宽用 4096×1024，正式版按目标像素密度检查边缘清晰度。使用 RCR_DEVICE=CPU、CUDA 或 OPTIX；不会在请求 GPU 失败后偷偷改用 CPU。
