# ADM-SKS V1.1 第一轮独立研发

以 [GitHub 基准 26a2ca5](https://github.com/zuicaiwenjiqiwu/RCR/commit/26a2ca5c03c2a26f2fff70cb0ea15e4ae0c1acfc) 为起点，三路独立实现；默认度规、轨道、命令和原始实验结果不变。实验使用 CPU FP64，命令在仓库根目录运行。固定的 `gw150914.npz`、单位、坐标和出处见[引擎说明](../../engines/binary_black_hole/README.md)。

| 工作包 | 验收重点 |
|---|---|
| [E13–E15](residuals/README.md) | 直接 3+1 约束与四维 Ricci 投影交叉验证；拆分 lapse 对外曲率和动量约束的影响；多时刻、步长、共同有效域对照 |
| [E16–E17](horizons/round1.md) | 高阶球谐 MOTS 曲面、独立节点及步长验证；仅对静态 Schwarzschild、Kerr 做事件视界生成元逆向积分基准 |
| [E20、E22](orbit_wave/README.md) | 保留 1.5PN 与 ET 轨道，同时接入真正 CBwaves 4PN 作对照；从有限提取半径的 NR 曲率模式积分出复应变 |
| E19 | [冻结 V1 并建立参数协议](merger/README.md)，首轮验证参数扫描与固定基准等价；不据此选正式窗口 |

## 第一轮结果

- **E13–E15：** 875M 的强场共同有效样本（$0.3<Q<0.8$），$12^3$ 采样的 $|\mathcal H|$ P95 为 1.443 → 0.384，细化至 $24^3$ 后为 3.204 → 0.599；细网格里仍有 262/692 个点变差。动量约束在该切片的这 692 点都改善，不能只解释为 lapse 缩放，$D_i f$ 项的抵消也重要。步长自收敛约二阶，不等于空间尾部量已收敛。
- **E16–E17：** Kerr 的 $L=16$ 球谐候选面面积相对误差约 $3.38\times10^{-9}$；固定系数并减半度规差分步长后，峰值膨胀率约 $5.41\times10^{-9} M^{-1}$，不采用同档拟合的更小读数作为物理精度。双洞只检验早期独立候选面。Kerr 的解析种子在 20 个单洞质量时间的反向演化中，采样切片最大位置差约 $5.49\times10^{-8} M_f$。
- **E20：** 对齐到 ET 在 450M 的频率及相位后，100–550M 内，现有 1.5PN 与作者 CBwaves 4PN 的相位 RMS 差分别约 0.0291 和 0.0857 rad。它们不是同规范下对同一个独立真值的误差，暂不换默认轨道。
- **E22：** ET 3088 个 $\Psi_{4,22}$ 样本的 FFI 重建，通过回算二阶导数的核对（相对 L² 差 $2.46\times10^{-4}$）；测试内改变截止频率和窗口后，应变相对变化最高 1.98%。没有无穷远外推或独立绝对标定。
- **E19：** 冻结基准与等价控制在 6 个试算时刻逐点一致。过渡窗缩短后，898M 的 $M^2|R|$ P95 由 0.0526 升至 0.1681。先保留基准；第二轮再把曲率、共同视界和光学结果放在同一坐标域比较。

## 复现与检查

~~~sh
python -m pip install -r engines/binary_black_hole/requirements.txt
python -m rcr test binary_black_hole
python -m rcr run binary_black_hole probe --config engines/binary_black_hole/examples/probe.json
python -m experiments.binary_black_hole.merger.protocol output/e19-round1
~~~

**不要把数值精度解释为物理验证完成。** 号差成立不等于真空方程成立；一个闭合 MOTS 不自动证明最外性，更不等于事件视界；固定坐标下的轨道误差包含规范和对齐差异；有限半径、单一模式的应变不是探测器时序。双洞共同事件视界、因果分类和二维光学验证留给第二轮。尚未使用完整 NR 四维度规做独立外部验证。
