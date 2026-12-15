# E35 / E37 | 双黑洞盘面辐射与未决光线

这是动态 ADM-SKS 的**实验**路径。V1 和 15M 窗口使用相同的处方气体与显示参数。不改生产后端，不用 V2；不把预算耗尽当作捕获。运行需要 NumPy、Pillow、PyOpenCL 及支持 FP64 的 OpenCL 设备；解析导数来自 E36。仓库根目录执行：

```sh
python -m experiments.binary_black_hole.disk_transfer.run output/disk256 --device gpu --width 256
python -m experiments.binary_black_hole.disk_transfer.run output/disk480 --device gpu --width 480 --step .125
python -m experiments.binary_black_hole.disk_transfer.run output/early --device gpu --width 480 --times 450 --step .0625
python -m experiments.binary_black_hole.disk_transfer.stress output/check.json --device gpu
```

设备不唯一时加 `--match` 子串。显式 `--device cpu` 可用 PoCL 复测；`--derivative central` 用 E33 中心差分。无隐式回退。实验默认每像素一条光线，80M 回溯，步长 0.25M。使用新目录。额外测试：环境变量 `RCR_BBH_OPENCL_TEST=cpu`，运行 `python -m unittest tests.engines.binary_black_hole.test_disk_transfer`，包括平直时空两段独立标量累积、横向多普勒和动态 E29 对照。

## 成像约定

- 450、800、875、895、898、910M 是**收光时刻**，非发射时刻。相机位于 (0,11,2.65)M，切片法向观察者，朝向原点，水平半视场正切 0.96。相同屏幕方向分别按当地度规建标架。沿过去方向用 E29 的归一动量变量作 RK4，在每段中点按实际事件时间取体发射；16M 背景球入射强度设零，不代表无穷远。盘外无雾，无吸收、闪光或按帧调亮。
- 盘是测试物质，不是 GRMHD。两个迷你盘的坐标中心、质量、间距 d 均固定用 V1 轨迹表；半径从 2.55m 到 min(6.9m,0.42d)，宽度不足 0.55m 时平滑减弱。以 S 表示截断三次 smoothstep，w=S((t−t_common+29)/28)。迷你盘振幅乘 (1−w)，共同盘振幅为 0.012+0.34w，内缘从 max(4.3,1.1d) 插值至 3.1 倍残余质量，外缘 9.65M。径向平方反比、双端渐消、垂向高斯（高宽比 0.089 / 0.073，截断 4σ），确定性的方位调制。盘半径是坐标尺度；速度是切片法向系的纯切向速度 0.72√(m/(R+m))，方向按实际空间度规归一。中心移动不等于求解了气体的整体平移、流体动力学或能量守恒。
- 取相机能量 1，g_n=exp(−L)/√(q γ⁻¹ q)，D=Γ(1−v·q/√(q γ⁻¹ q))，g_e=g_n/D。发射系路长 dℓ_e=αD |dt|。光薄总强度累加 g_e⁴ j dℓ_e；单频公式是 g³，多一幂来自频率积分。R 通道保存相对总强度，G、B 按每个发射位置的归一半径映射金红色，不预测可见光谱。见 [模型说明](../../../docs/research/binary_black_hole/accretion_disk_model.md)、[Younsi et al.](https://arxiv.org/abs/1207.4234)、[d’Ascoli et al.](https://arxiv.org/abs/1806.05697)。气体参数及过渡是本实验假设，不是文献标定。
- 每个 `时刻/{v1,wide}/` 的 `disk_linear.npy` 是线性 RGB；`accretion_disk.png` 使用固定 1−exp(−4I) 再转 sRGB；`optical.png` 另叠未决斜纹。三组分及诊断在 `radiance.npz`，`frequency_shift.npy` 为贡献加权 g_e，无发射填 NaN。频移不是背景球频移。`status.npy`、`ray_status.png`、`causal_uncertainty.png` 保留未决与错误，白色为非背景球；图例见 `render_validation.json`。`model_difference.png` 是两模型部分辐射之线性绝对差按相同曝光显示，非 NR 真值误差。

## E35 有限后段核查

只约束**实际走完的离散中点和**。用后段所有中点实测的最大 g_n，不用末端值。由于此处 α≤1、速度小于 0.5、D≥1/√3、三组分发射率和至多 2.352，长度 T 的后段总贡献不超过
`2.352 × 3^(3/2) × T × max(g_n)^4`。这不是连续路径的严格界，也不能推断尚未追迹的后段：若有再蓝移、其他光源、背景或更长传播，需重新证明。**没有提前终止，也没有几何捕获判定。**

[PoCL FP64 实测](stress_pocl.json)：沿用 E29 898M 旧相机 32² 网格和 13M 球，步长 0.25、0.125M。两步长下 V1 / 15M 均为 291 / 287 条未决，全部保留非零前景；160→320M 离散发射增量均为零，两步长中的最大上界分别为 1.26×10⁻⁶⁶、5.38×10⁻⁶⁶（向上取整）。V1 的 291 条旧保护光线在宽窗口下有 7 条抵达背景球，说明样本身份也依赖模型。以上结论不能套用至 80M 成像预算。

另在 E37 新相机 96×54 上以像素中心立体角加权。898M 步长减半后，V1 / 15M 相对通量变化为 0.0110% / 0.00863%，最大显示码值差 4 / 7，状态未变。但 450M 两窗口相同，0.25→0.125M 通量变化仅 0.0363%，仍有 340/5184 像素差超过 8 级，P99=26；0.125→0.0625M 降到 43 个、P99=8。淡环状条纹需优先检查薄盘采样，不能视作物理亮环。告警条件为通量变化超过 1%、逾 1% 像素差超过 8 级或状态改变，属于工程筛查，不代表逐像素收敛。下一步应做薄层局部细分与空间抗锯齿，不能仅凭通量稳定就放行正式渲染。

第六轮 E40–E42 的可选电影模式及收敛记录见 [film.md](film.md)。
