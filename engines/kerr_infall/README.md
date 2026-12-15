# Kerr 跨视界引擎

NumPy 双精度世界线与局域标架，CPU 或 OpenCL 光线传播。[模型与验证](../../docs/architecture/horizon/physics_validation.md)中有假设和独立参考解。探针依赖 Pillow、NumPy 和支持 EXR 的 OpenCV。

`python -m rcr run kerr_infall probe --config experiments/kerr_infall/probe.json` 使用[物理初值](examples/probe.json)生成 EXR 光场、状态图和求解统计。event 可选 exterior、horizon 或 interior。设备运行加 --set execution.backend=opencl。
