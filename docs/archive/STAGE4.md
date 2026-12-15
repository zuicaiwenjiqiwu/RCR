# RCR 0.3 · 动态环境光和混合渲染

## 本机运行

Windows x64，Node.js 22.2+、Python 3（本机 3.13）及 numpy、opencv-python（本机 OpenCV 4.12，启用 OpenEXR）。Blender 使用 CPU Cycles。便携版在 runtime/blender-4.5.17-windows-x64/blender.exe，可直接打开。未注册系统文件关联。runtime 和 output 已忽略，复制仓库时要单独携带或下载运行时。

[Blender 官方 4.5 LTS 目录](https://download.blender.org/release/Blender4.5/) 中的 Windows x64 ZIP 已与同目录 blender-4.5.17.sha256 比对。校验值为 282b9bfc14065d6341c0d70d83992f80bde09d99e0099bff260c94bbec93803d。更换运行时可向 hybrid.py 传 --blender 路径，probe.py 的第一个可选参数也接受路径。

~~~powershell
npm run verify
npm run hero
npm run hybrid
python pipelines/hybrid/check_clip.py output/hybrid 0 143
~~~

静帧在 output/hero/0048.png，可编辑的 Cycles 前景在 output/hero/0048/observation.blend。打开后用数字键盘 0 进入摄影机视图，F12 渲染透明前景。该文件内嵌第一个曝光子样本的环境贴图。最终合成由 Python 执行，完整镜头由 JSON 和脚本驱动。视频在 output/hybrid/clip-0-143.mp4。运行 --save-scene 会强制重算范围首帧，若编辑了场景请另存。

## 自定义镜头

~~~powershell
node engines/kerr/cli/cli.js engines/kerr/examples/inclined.json output/inclined.json
python pipelines/hybrid/hybrid.py output/inclined.json engines/kerr/examples/hybrid.json output/take 20 30 --workers 4 --video
~~~

首尾均含，镜头帧号从 0 开始。可复制 hybrid.json 改 width、envWidth（偶数）、envLevel、level、step、temporal、samples（Cycles）、disk、bloom、exposureEV。MP4 要求画幅为偶数且各帧相同。自定义前景可在配置加入 "asset" 字段，值为相对配置文件的 .blend 路径。将本地几何及灯光放进 RCR_Foreground 集合，打包材质纹理。Blender 帧号为 RCR 帧号加 1。适配器保留 RCR 相机和世界。不要在自定义集合里放置额外相机或整片不透明背景。

## 各模块约定

**M08**　engines/kerr/src/rendering/environment.js 在随观察者运动的正交标架上对全天空直接追迹。每个子时刻产生独立的 2:1 经纬 EXR，线性值不作显示变换，skyMean 用每行固体角积分归一化。视窗外的光也可照射舱内。世界坐标按 $(X,Y,Z)=(d_\psi,-d_r,-d_\theta)$ 排列。固定相机姿态时前向为 +Y，上为 +Z，右为 +X。环境贴图在标架中定义，镜头转向只作用于摄影机。

**M09**　pipelines/hybrid/plates.js 输出每个时刻的姿态和焦距。pipelines/blender/cycles.py 按垂直传感器 24 mm 设置 $f=12/\tan(\mathrm{FOV}_y/2)$，使用世界四元数和 Blender 相机基变换。原点是局域观测事件，示例舱体随局域标架运动。默认观测舱由几何、金属、密封圈和发光显示台构成，仪表是装饰。小尺度舱内采用欧氏几何，整个舱体共享观测点的入射辐射场，忽略舱内位置差引起的引力梯度。

**M10**　每个子样本保留 bg、env、fg 三种 32 位浮点 EXR。fg 为预乘透明度的前景，按 $C=C_{\rm fg}+(1-\alpha)C_{\rm bg}$ 合成。根据子帧 EV 加权，在线性空间作快门平均，保存 combined.exr。预览再施加全局曝光、双尺度泛光、Reinhard 与 sRGB 编码。hero 使用两次快门采样，视频为节省计算每帧取中心时刻。舷窗开口不含折射玻璃，未实现景深或跨帧降噪。

**M11**　pipelines/hybrid/hybrid.py 用并行 Node 子进程准备图层，每 24 帧一个 Blender 后台批次。输入序列、参数、程序、Blender 可执行文件和可选资产共同参与 SHA-256 缓存键。每帧合成后原子写入 done.json，下次校验产物散列，完整帧直接复用。中途退出可能重算尚未提交的整个批次。同一输出目录同时只运行一个任务。新镜头用独立目录，旧范围外的文件不会清除。当前为单机 CPU 调度。

**M12**　pipelines/hybrid/probe.py 将世界方向编码为 RGB，通过真实 Cycles 的非零三轴旋转相机回读，与 RCR 独立生成的视线比较。方向校验覆盖轴顺序、上下翻转、经度、旋转与 FOV。pipelines/hybrid/check_clip.py 检查每帧的散列、前景透明度、求解状态、帧率和视频逐帧解码误差，报告存入 validation.json。统计中的 rays 不重复计算重试。数值校验不涉及材料实测或吸积盘物理标定。
