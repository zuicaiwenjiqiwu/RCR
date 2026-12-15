# 参考实现计划（Phase 0 设计稿，尚未实现）

**执行顺序：先复现和隔离，再写功能。** 保留 V1 工作树和既有配置。调研对应的公开基线是 `phase02/spherical-hpc@8f73355773e33c0a67ce881afd2e08df699acb31`，它验证过 45 秒 Kerr 影片，但 Git 树中未发现名为 wormhole 的跟踪路径；不能据此否定本机另有虫洞项目，也不能拿 Kerr 影片代替虫洞基线。

已在 Windows RCR 发现虫洞原型：当前分支为 `codex/flyby-native-1080p@2dd4783`，`tools/wormhole/` 与 `src/gpu/wormhole.cl` 尚未被 Git 跟踪。先审阅并备份这一工作树；本轮未移动或提交这些文件。优先沿 `tools/wormhole/render.py` 的 `main → run → render` 和 `finish`、`model.py` 的 `initial / reference`、`validate.py` 的 `static_limit / symmetry` 以及 `device.py / sky.py` 定位基线。只定位了入口，未运行原渲染或验证已支持的物理配置。

## A. Phase 1 先定基线
1. 查实际虫洞分支/目录、度规模型和参数、10/15 秒配置及生成命令。固定 commit、环境、输入资产和首尾帧；独立分支，不覆盖已有文件。
2. 读现有 Kerr 入口：`engines/kerr_infall/physics/observer.py` 的 `Worldline`、`engines/kerr_infall/physics/rays.py` 的 `launch → trace_rays`、`productions/beyond_the_horizon/rendering/fields.py` 的 `Fields`、`engines/kerr_infall/physics/radiation.py` 的 `sky_rgb`。旧 JS `engines/kerr/src/rendering/beam.js` 已有 `footprint`、`sampleImage`、`shutterTimes` 可审计，不假定已接入虫洞或分支安全。缓存键必须包含模型、观测系、精度及采样策略。
3. 各取喉前、喉内、喉后以及最强光晕附近的代表帧。固定曝光分别输出 universe_id、direction、g、Jacobian、stars-only、nebula-only、raw HDR、PSF/glare-only、final。一次只改变一个因素：无 glare → 网格/稀疏点源 → 提高像素采样 → 收紧积分容差 → 增加时间样本。若网格在 raw 层已有对应结构，先保留物理像；若只在 glare 层出现则查 PSF 翼、叠加和边界。
4. 同一场景固定两档 960×540、1920×1080；记录设备、单帧 wall time、中位数/高分位、步长/步数、分类、失败率、缓存、显存、编码耗时。旧 1080p Kerr 结果只用于对照部署，不用作虫洞性能承诺。

## B. 两套独立几何参考，CPU 双精度
- 第一套：Ellis 全局带符号 `l`；ODE 与守恒量化简后的独立积分交叉验证。输出 `universe_id, direction, class, error, g, steps`。核对直接穿越、同侧返回和临界未解析三类。
- 第二套：James 等三参数静态虫洞，按原文公式实现独立参考；使用两张标有经纬线和北极的天球，做同侧/穿越、对称性和临界两侧映射。比较数值收敛趋势，不将参考图的颜色当作真值。
- 再引入明确标记的简化 Teo 型旋转参考。用 [公式登记](EQUATION_REGISTRY.md) 的闭式跨喉测试和单积分测试；只有模型与初值精确匹配才用给定数字。零旋转退化须通过，跨喉没有方向/时间跳变；靠近临界值的未收敛样本不得伪装成另一宇宙。
- 初始门槛（建议值）：光滑、非临界参考角误差 < 1e-5 rad；标准化零约束和 Killing 量漂移 < 1e-8（设置明确的尺度，测试记录极值和分位数）。临界区域用容差、终止半径及最大步数扫描，不承诺逐光线绝对误差。后续按数据调整并留理由。

## C. 成像和资产
- 先做宇宙分支 + direction 可视化，再做切平面 footprint；分支一致时才做线性拟合，临界像素自适应细分，预算用尽给出误差标记。
- 先以可控合成星做通量/时间回归，再导入小型真实星表 A 和固定种子的人工星表 B。分别检查波段零点、去重、方向历元和 PSF 通量。
- 线性 HDR → 单次相机 PSF（或统一核心与翼）→ 曝光 → tone map → 输出。用脉冲、暗场、均匀场、亚像素平移和边缘漏光回归。保持全部光学效果可旁路。
- 两套离线星云先做均匀介质、纯吸收、纯发射；再用同一曝光比较“暖色丝状发射 + 暗尘埃带”和“冷色方向性反射弧”。以灰度 A/B 和接缝测试验收，媒体类型标签不能当作光谱物理正确的证明。

## D. 开发门
完成调研验收和 Phase 1 后再进入实现；先小样与诊断层，再 GPU/全长度测试。加独立 starter fixture 后复跑 V1；不把预览效果作为测地线收敛证据。除资料研读和现有入口定位，本阶段没有运行渲染、重建参照图或通过上述门槛。
