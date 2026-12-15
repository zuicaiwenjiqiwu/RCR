# Kerr 外部引擎

Node.js ≥22.2。由 [API](src/index.js) 导出轨道、投影、吸积盘、采样和场景协议。单位与关键帧定义见[项目指南](../../README.md#kerr-数据结构)。从根目录运行 `python -m rcr run kerr render --config experiments/kerr/preview.json`。输入场景和渲染设置分开，产物为 sequence.json、PNG、可选 PFM 及采样统计。设备后端见 [OpenCL 指南](../../docs/guides/GPU.md)。
