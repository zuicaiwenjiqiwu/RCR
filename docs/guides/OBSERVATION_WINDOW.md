# 《掠过黑洞》舷窗资产

`assets/spacecraft/observation_window.blend` 是可编辑资产。RCR 只导入 `RCR_Foreground` 集合；单独打开文件可用随文件保存的检查相机造型，但正式透视沿用 RCR 的逐帧相机。资产坐标以米为单位，X 右、Y 前、Z 上。压圈、密封条、玻璃、窗井及舱壁是独立对象。全部材质为程序材质，没有外链贴图。

## 复现第 48 帧

1. 安装 Node.js 22.2+、包含 OpenEXR 写入支持的 OpenCV（已验证 4.12.0.88）和 NumPy；设环境变量 `OPENCV_IO_ENABLE_OPENEXR=1`。
2. 在仓库根目录执行：

```sh
node engines/kerr/cli/cli.js engines/kerr/examples/inclined.json output/inclined.json
python pipelines/hybrid/hybrid.py output/inclined.json engines/kerr/examples/observation_window.json output/window-hero 48 --blender "/path/to/blender"
```

输出为 `output/window-hero/0048.png`；同目录子文件夹中有线性 HDR 的背景、环境光、预乘前景和合成图层。Windows 把 `--blender` 的值换成实际的 `blender.exe` 路径。如果本地 Blender 支持 OpenImageDenoise，可以在镜头配置开启 `"denoise": true`。

此镜头关闭吸积盘。冷蓝色的远景星带是艺术指定的远处光源；RCR 回溯光线形成弧线，直视镜头与照明全景共用它，不是在图像上贴环。带 `skyTint` / `skyBand` 的镜头暂用 CPU 追迹，OpenCL 未实现这两个镜头参数。玻璃仅有弱反射，不模拟厚玻璃的图像折射。两颗琥珀灯有自发光，但没有任何青色发光灯带。

若需重建模型：

```sh
blender -b --factory-startup --python-exit-code 1 -P pipelines/hybrid/make_viewport.py -- assets/spacecraft/observation_window.blend
```
