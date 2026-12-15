# RCR Horizon v1 接口

配置文件：[production_config.json](../../../productions/beyond_the_horizon/configs/production_config.json)。帧从 0 起算，连续区间为左闭右开。各进程都应使用同一份配置、相同后端和精度，使用新的输出子目录来改变物理参数。

- 几何单位 `G=c=M=1`，时空号差 `−+++`。入射 KS 笛卡尔 `position=(T,x,y,z)`，`tetrad` 每行为一个四矢量，依次是四速度、右、上、前。局部三元方向为 (右,上,前)；水平角正值向右、俯仰角正值向上，均为度。球面等距柱状中央朝前，向右四分之一周朝右，上端是天顶；经度环绕、纬度钳位。
- `solve_worldline(**worldline)` 返回 `tau_horizon`、`tau_end`（单位 M）与 `sample(tau_M)`。`states/NNNN.json` 中 `time_s` 是电影秒；`proper_time_s` 与有符号 `time_to_horizon_s` 是船上固有秒，`radius` 是 KS 径向坐标（M），`tidal_gradient_s2` 是局部电曲率最大特征值绝对值（s⁻²）。`horizon_status` 是已知时空的导航推断。参考光线方向 [0,0,−1]，没有外部光源命中则 `frequency_shift=null`，不补假读数。
- `trace_rays(state, directions, backend=..., precision=...)` 的方向形状为 (...,3)，输出 `rgb` 是未调色的线性 RGB，`shift` 是观测频率/发射频率；`status`、`steps` 是每条光线的状态、步数。`perspective/` 和 `panorama/` 为浮点 EXR。`diagnostics/{perspective,panorama}/` 保留状态 PNG 和 JSON；`counts` 顺序为 0 外部天球、1 局部光源（保留）、2 模型边界、3 无光源、4 步数上限、5 数值失败。4、5 以品红标注，诊断图分别标橙和粉。失败不是正常黑影。CPU 记录背景命中光线的零约束与轴角动量最大误差；GPU 未提供的量为 null。
- 合成入口 `film.composite(sky,state,cabin=...,panorama=...,hud=...,layers=...)` 返回 RGB8。使用 `--layers` 可另存逐帧天幕、舱室、照明、玻璃、调色及字幕。未调色 EXR 和有固定显示变换的 `physical_display/` 分开。`panorama_display/` 是全景放映版。电影屏幕不再叠加第二次光行差。
- `production_config.json` 记录物理程序摘要、实际分辨率和精度；`composite_config.json` 记录分层与摄影参数。`verified/` 校验输入与成片，`metrics/` 逐帧计时。插值全景的耗时归首次计算它的帧；Blender 在预烘焙阶段执行，不伪报逐帧耗时。跨机同名 GPU 不一定逐位一致，性能对照建议使用新目录。
