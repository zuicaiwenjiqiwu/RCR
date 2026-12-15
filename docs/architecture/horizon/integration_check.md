# 《越过视界》｜集成与复现

## 拿到代码后先跑什么

本片与《掠过黑洞》使用独立的入口和缓存。依赖和队列设置见 [部署](hpc.md)。以下命令从仓库根目录执行；若使用原生 bootstrap，先运行 `source runtime/env.sh`。

```bash
# 核对度规、飞船轨迹、相机及输出时间映射
python -m productions.beyond_the_horizon.validation.audit

# 不需要 GPU：验证外视界一帧的全链路
RCR_DEVICE=CPU python -m productions.beyond_the_horizon.render --profile smoke --mode single \
  --frame 312 --output output/horizon-smoke --layers

# 实际已分配并通过逐光线对照的 NVIDIA GPU，即可尝试：
# export RCR_DEVICE=CUDA
# python -m productions.beyond_the_horizon.render --profile draft --mode full --backend opencl \
#   --precision fp64 --output output/horizon-draft
```

同样的参数和目录重跑可复用通过散列校验的帧；改物理配置、数值实现或输出规格后换新目录。正式 GPU 作业先走 [Slurm 对照与代表帧](hpc.md#3-提交与断点)，不是把这条长片命令放在集群登录节点。

## 验收口径

- 影片目标为 45 秒，事件视界恰在第 26 秒（0 起算：12 fps 的第 312 帧或 24 fps 的第 624 帧）。默认物理案例从 8 M 处开始，赤道 Kerr、a/M=0.7、4.30×10⁶ 个太阳质量，过界固有时约 206.17 秒。播放时间只映射已经求出的世界线，不参与动力学。
- **draft** 输出 480×270 / 12 fps；舷窗视线逐帧按 240×135 追迹再升采样，照明 128×64 全景每 3 帧精算，间隔内插。**test** 为 960×540 / 24 fps，每帧独立定向追迹与全景，积分步长较小。二者不能互作画质或耗时基准。
- 流程分别保存未调色的线性 EXR、可读的状态分布、物理预览、三窗合成、HUD、音频和编码报告。某些真实光线受源模型边界限制；数值失败与步数超限进入诊断，不能混为阴影。
- 舱内由同一时刻的物理全景驱动三个方向的预计算照明基底，近似反射而非对完整机身逐帧解全局光照。蓝色来自独立的调色、器材与光源模型，不是事件视界发光。
- 新项目的 Git 变更仅包括源码、配置、测试与文档。可编辑的三窗 Blender 资产由脚本独立生成。旧版《掠过黑洞》的 LFS 资产、正式输出和渲染脚本没有被替换。

## 核对结果与未验证范围

- 37 项旧 Node 测试、4 项旧短片包装测试、旧 Slurm 模拟测试通过；22 项第二阶段测试（含真实 Cycles 图集透光）、8 项节点工具与 PoCL 测试通过。
- 独立求积和曲率测试见 `tests/engines/kerr_infall/test_beyond_independent_physics.py`；默认镜头穿越固有时的误差 6.12×10⁻¹¹ M；整段 1080 个观测事件的最大标架缺陷 1.18×10⁻¹⁰。计算方法参照 [Cartesian Kerr–Schild 的数值积分工作](https://arxiv.org/abs/1706.07062)。
- 云端实际只用了 NumPy、PoCL CPU OpenCL 和 CPU Cycles。未验证这版在 RTX 5060 或交我算 A100 MIG 上的驱动精度、显存峰值或作业耗时；未提交校园作业。不能用上一部短片的 A100 数据替代今次基准。
- 第一版物理范围是赤道自由下落轨迹和远处固定合成星空，停在内视界前的模型区间。无其他宇宙光源、吸积盘、穿越奇点或飞船解体模拟。光谱与潮汐模型的限定见 [物理验证](physics_validation.md)。
