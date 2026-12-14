# 开源项目源码追踪

固定提交和路径定位为阅读入口。这里是静态阅读，未编译或运行第三方渲染器；“参考”不等于“已移植”。

## GYOTO（R10）：可更换度规、相机与辐射模型

审阅版本 [6ae21dad7748662f46cb694698405b9358b1b993](https://github.com/gyoto/Gyoto/tree/6ae21dad7748662f46cb694698405b9358b1b993)。
1. [Scenery::rayTrace](https://github.com/gyoto/Gyoto/blob/6ae21dad7748662f46cb694698405b9358b1b993/lib/Scenery.C#L350) 分配像素；[Scenery::operator()](https://github.com/gyoto/Gyoto/blob/6ae21dad7748662f46cb694698405b9358b1b993/lib/Scenery.C#L704-L762) 向 Screen 请求初态，填 Photon 后调用 hit。
2. [Screen::getRayTriad](https://github.com/gyoto/Gyoto/blob/6ae21dad7748662f46cb694698405b9358b1b993/lib/Screen.C#L486-L538) 将像素变为屏幕角；[观察者基底分派与局部方向构造](https://github.com/gyoto/Gyoto/blob/6ae21dad7748662f46cb694698405b9358b1b993/lib/Screen.C#L733-L785) 调用 [Metric::Generic::observerTetrad](https://github.com/gyoto/Gyoto/blob/6ae21dad7748662f46cb694698405b9358b1b993/lib/Metric.C#L755-L824)。保留对观察者类型和坐标表示的显式检查。
3. [Photon::hit](https://github.com/gyoto/Gyoto/blob/6ae21dad7748662f46cb694698405b9358b1b993/lib/Photon.C#L567-L681) 逐步积分、查询 metric stop condition 以及物体 Impact。[Astrobj::processHitQuantities](https://github.com/gyoto/Gyoto/blob/6ae21dad7748662f46cb694698405b9358b1b993/lib/Astrobj.C#L164-L257) 计算发射系频率、路径元与谱强度变换；[频率通道辐射处理](https://github.com/gyoto/Gyoto/blob/6ae21dad7748662f46cb694698405b9358b1b993/lib/Astrobj.C#L397-L426) 再交给物体实现 `radiativeQ`。
4. **借鉴**：Scenery 调度、Screen 发射、Metric 定义微分方程及域、Photon 保存逐光线终止、源模型返回局部物理量。**不照搬**：KerrBL 常数、单域截止或具体吸积盘类不适用于双端虫洞；不要引入 GYOTO 依赖来替代可验证的小型参考解。

## RAPTOR（R11）：测地线与局部辐射转移分开

审阅版本 [08cb9a2bba526dc7f0ee91e59ff7e178d0e709a1](https://github.com/tbronzwaer/raptor/tree/08cb9a2bba526dc7f0ee91e59ff7e178d0e709a1)。
1. [main](https://github.com/tbronzwaer/raptor/blob/08cb9a2bba526dc7f0ee91e59ff7e178d0e709a1/main.c#L95-L145) 初始化模型与观测频率，进入 [calculate_image](https://github.com/tbronzwaer/raptor/blob/08cb9a2bba526dc7f0ee91e59ff7e178d0e709a1/core.c#L74-L113) 的并行像素循环。
2. [integrate_geodesic](https://github.com/tbronzwaer/raptor/blob/08cb9a2bba526dc7f0ee91e59ff7e178d0e709a1/integrator.c#L149-L278) 发射光子，计算随位置/动量变化的几何步长，再按编译设置推进 RK2/RK4/Verlet。它不是按局部误差嵌入估计自适应的 DOP853。度规、初值和边界假设须分别查清；[initialize_photon](https://github.com/tbronzwaer/raptor/blob/08cb9a2bba526dc7f0ee91e59ff7e178d0e709a1/metric.c#L650-L729) 不是任意运动观察者的现成接口。
3. [radiative_transfer](https://github.com/tbronzwaer/raptor/blob/08cb9a2bba526dc7f0ee91e59ff7e178d0e709a1/radiative_transfer.c#L49-L102) 从 GRMHD 流体取 u、介质参数及局部频率，用系数更新 τ 和不变量强度贡献。当前 C 树里的 `jν/ν² exp(−τ) Δλ` 是特定后向累加实现，含 cgs 换算与光深截断，不能等同于本计划对局部均匀段使用的解析更新。
4. **借鉴**：分离 RaySample 与 MediumSample、以局部频率求辐射系数、为时间依赖度规/介质保留样本坐标。**不照搬**：GRMHD 输入、同步辐射系数、黑洞内外半径和早停阈值。不要将 RAPTOR II 的偏振功能算成该 C 提交已核验能力。

## 附图中的 Gargantua

名称不是唯一仓库标识。DNGR 的原始论文可引用；未把任何同名社区仓库视为 DNEG 官方实现。可参考 [nicolasgfx/gargantua](https://github.com/nicolasgfx/gargantua) 的自述，它定位为第三方 CUDA 重实现，不作为 Phase 0 必选或已核验算法来源。若要采用，另行固定版本并核验许可证、精度和相机约定。

## Eric Bruneton · black_hole_shader

静态追踪已检出的 GLSL；未启动 demo。论文算法 1 的名称和着色器入口容易混淆。

- [fragment_shader.glsl:180–182](https://github.com/ebruneton/black_hole_shader/blob/e72b3f293409893a6fa25528b29572c96fc57f57/black_hole/demo/camera_view/fragment_shader.glsl#L180-L182) 的 main 进入 [model.glsl:271–333](https://github.com/ebruneton/black_hole_shader/blob/e72b3f293409893a6fa25528b29572c96fc57f57/black_hole/model.glsl#L271-L333) 的 SceneColor。第 297 行调用 **RayTrace**，它是 [demo 回调:81–94](https://github.com/ebruneton/black_hole_shader/blob/e72b3f293409893a6fa25528b29572c96fc57f57/black_hole/demo/camera_view/fragment_shader.glsl#L81-L94)，按 LENSING 分派到 **TraceRay** 或 TraceRayEuclidean；前者在 [functions.glsl:344–399](https://github.com/ebruneton/black_hole_shader/blob/e72b3f293409893a6fa25528b29572c96fc57f57/black_hole/functions.glsl#L344-L399) 查 LookupRayDeflection 与 LookupRayInverseRadius。RCR 只借用“可切换无透镜对照”，不把查表器接进虫洞。
- 返回后分开取 GalaxyColor 与 [StarColor → DefaultStarColor](https://github.com/ebruneton/black_hole_shader/blob/e72b3f293409893a6fa25528b29572c96fc57f57/black_hole/demo/camera_view/fragment_shader.glsl#L97-L138)；[model.glsl:110–170](https://github.com/ebruneton/black_hole_shader/blob/e72b3f293409893a6fa25528b29572c96fc57f57/black_hole/model.glsl#L110-L170) 计算面内差分、选 LOD、枚举候选纹素、经 StarTextureColor 取子位置、加权求和。超大足迹切换采样路径；示例从颜色位构造子位置。SceneColor 再做 Doppler。第 319 行的放大上限 10⁶ 和第 329 行的面积下限依赖演示纹理与数值保护，不是物理常数。科学模式应保存触发位置，对照有限源参考而非照搬裁剪。

## Gaia Sky · 分页与显示是两个环节

已静态读 Java 与 GLSL，未构建应用。以下是两个独立路径，不暗示 Java 直接调用某个片元函数。

- [OctreeUpdater:71](https://github.com/langurmonkey/gaiasky/blob/c7fbca9fe4aaa927f508d36939cddd63a4e8d054/core/src/gaiasky/scene/system/update/OctreeUpdater.java#L71) → [OctreeNode.update:621–677](https://github.com/langurmonkey/gaiasky/blob/c7fbca9fe4aaa927f508d36939cddd63a4e8d054/core/src/gaiasky/util/tree/OctreeNode.java#L621-L677)：计算 2 atan(radius/dist)，可见性判断、缺页入队、衰减 opacity，再向子节点递归。这里的张角不是用于测光的立体角。
- [星群顶点着色器:98–117](https://github.com/langurmonkey/gaiasky/blob/c7fbca9fe4aaa927f508d36939cddd63a4e8d054/assets/shader/star.group.quad.vertex.glsl#L98-L117) 计算 quadSize 和 v_col；[片元着色器:28–44](https://github.com/langurmonkey/gaiasky/blob/c7fbca9fe4aaa927f508d36939cddd63a4e8d054/assets/shader/star.group.quad.fragment.glsl#L28-L44) 使用 profile、核心增亮与 saturate。可借鉴数据组织，不把饱和后的结果作为线性 HDR 真值。

## PBRT-v4｜先看参数含义，再决定借用哪一层

静态追踪 [mmp/pbrt-v4 @ 20e41fd](https://github.com/mmp/pbrt-v4/tree/20e41fd83789f12550e2c31b2047898c9e20e46c)，未构建、未执行、未迁入代码。

1. CPU [VolPathIntegrator::Li，953–1065](https://github.com/mmp/pbrt-v4/blob/20e41fd83789f12550e2c31b2047898c9e20e46c/src/pbrt/cpu/integrators.cpp#L953-L1065) 在表面之前处理介质，调用 SampleT_maj，回调按吸收、散射、虚碰撞分类。第 1000 行的发射估计含 σ_a × Le。RCR 的体发射系数 j 不可直接塞入 Le；否则在 σ_a=0 时会抹掉纯发射星云。
2. [SampleT_maj，725–796](https://github.com/mmp/pbrt-v4/blob/20e41fd83789f12550e2c31b2047898c9e20e46c/src/pbrt/media.h#L725-L796) 按介质派发，归一化方向并缩放 tMax → SampleRay → iter.Next → 按消光上界采样指数自由程 → SamplePoint → 回调。[GridMedium，265–342](https://github.com/mmp/pbrt-v4/blob/20e41fd83789f12550e2c31b2047898c9e20e46c/src/pbrt/media.h#L265-L342) 将位置属性查询与沿光线分段分离。可借鉴接口，先用确定性步进；该欧氏参数归一化不能直接作用于零测地线四动量。
3. [WavefrontPathIntegrator::SampleMediumInteraction，22–105](https://github.com/mmp/pbrt-v4/blob/20e41fd83789f12550e2c31b2047898c9e20e46c/src/pbrt/wavefront/media.cpp#L22-L105) 也调用 SampleT_maj，并在[255–269 行](https://github.com/mmp/pbrt-v4/blob/20e41fd83789f12550e2c31b2047898c9e20e46c/src/pbrt/wavefront/media.cpp#L255-L269)分派散射阶段。值得学的是阶段拆分，不是现在改写 OpenCL。
4. [HGPhaseFunction::p](https://github.com/mmp/pbrt-v4/blob/20e41fd83789f12550e2c31b2047898c9e20e46c/src/pbrt/media.h#L43-L60) → [HenyeyGreenstein](https://github.com/mmp/pbrt-v4/blob/20e41fd83789f12550e2c31b2047898c9e20e46c/src/pbrt/util/scattering.h#L49-L58)。两方向都指离散射点，分母基项是 1+g²+2g(wo·wi)。若定义为物理传播的入、出方向，改用负号。g>0 时前向应更亮；g=0 时 p=1/(4π)。实现钳制至 ±0.99 是数值选择，不是尘埃规律。
