# 越过视界

运行 `python -m rcr produce beyond_the_horizon --config productions/beyond_the_horizon/configs/preview.json`。使用 NumPy、OpenCV 和 Pillow，默认 smoke 档第 312 帧，生成透视和全景 EXR、状态与诊断。设置 RCR_BLENDER 并添加 --set stage=all 可合成舱景，--set cabin=spherical 选择球形舱罩。参见[接口](../../docs/architecture/horizon/interface_specification.md)和[部署](../../docs/deployment/README.md)。
