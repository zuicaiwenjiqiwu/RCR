# 《越过视界》｜工程边界与设计决策

本片独立于上一部《掠过黑洞》。已有的 `engines/kerr/src/physics/physics.js` 与 `engines/kerr/vendor/kerr.js` 用入射球形 Kerr–Schild 坐标、Mino 参数及 RK4；并非因为使用了 Boyer–Lindquist 坐标才不能进入视界。限制来自 `exterior()` 的 ZAMO 参考系、逐事件重建的 boost，以及 `engines/kerr/src/physics/lens.js` 在外视界半径附近设定的阴影截断。不能删掉一个判断，就让旧标架在内部继续工作。旧 API、蓝色天幕、OpenCL 和原 20 秒渲染路径保持独立，可作视界外的对照组。

1. `engines.kerr_infall.physics` 按轨道初值积分一次类时世界线，平行移动舱体轴。所有模块读取同一次积分的事件数据。默认是赤道、非极端 Kerr、内向分支；不声称已覆盖任意倾斜姿态和穿越内视界。
2. `productions.beyond_the_horizon.timeline` 使用连续单调的分段 Hermite 时间映射。数值解先给出过界固有时，再将该事件排在第 26 个电影秒；转头只在相机局部空间用五次缓动，时间伸缩不改变四速度。前窗 → 左窗 → 前窗 → 右窗 → 前窗；水平视场 112°，侧看 64°。即使前方大部分视野变暗，侧窗仍有来自外部天球的光；不补人造“视界边框”。
3. `engines.kerr_infall.backends` 提供方向采样、OpenCL 与 EXR；`productions.beyond_the_horizon.rendering.fields` 为同一个事件追踪观察方向和照明全景。诊断图、辐射度、频移与电影调色相互独立。参考频移是舱体后方一条光线的结果，并非跟踪同一颗星的光谱。
4. `productions/beyond_the_horizon` 从 Blender 几何体生成舱体响应图层，重投影到每帧视线，以同一物理天空驱动照明。其三向响应是线性近似，不是每帧重跑完整路径追踪。HUD 与音频独立生成。上一代 `assets/spacecraft/observation_window.blend`、`flyby_ship.blend` 和外景合成保留，未把单侧窗当作三窗舱体。
5. `productions.beyond_the_horizon.render` 使用平台公共互斥目录锁；当前单目录串行分段、逐文件校验和编码验收。CPU 可分块多进程；每个 OpenCL 作业内仅串行使用一个设备上下文。原 `deploy/slurm/flyby/submit.sh` 只服务 20 秒项目，新作业走 `deploy/slurm/beyond_the_horizon/`，不要混用。

[运行与交付](development_plan.md) · [接口](interface_specification.md) · [基准](baseline_report.md)
