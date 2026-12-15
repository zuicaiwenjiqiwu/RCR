# E20 / E22：轨道与独立数值波形

以 RCR **26a2ca5c03c2a26f2fff70cb0ea15e4ae0c1acfc** 为基准；不改动默认混合轨道、度规或成片。以下命令均在仓库根目录。已实跑 Linux x86-64、GCC 14、Python 3.12、SciPy 1.17。输出的两个 JSON 随代码保留以便比对。

## 复跑

```bash
python -m pip install 'numpy>=1.26' 'scipy>=1.11' 'matplotlib>=3.8'
# 仅 E22 离线运行（已有 ET 样本）
python -m experiments.binary_black_hole.orbit_wave.run output/wave
# E20：作者包只放 output，SHA 不符即终止。每次构建使用新目录。
mkdir -p output/bbh-hybrid
curl -fL https://zenodo.org/records/10841021/files/public_repo.zip -o output/bbh-hybrid/public_repo.zip
python experiments/binary_black_hole/orbit_wave/build_cb.py output/cb-coarse 1e-6
python experiments/binary_black_hole/orbit_wave/build_cb.py output/cb-fine 5e-7
python -m experiments.binary_black_hole.orbit_wave.run output/orbit-wave --cb output/cb-coarse/cb.npz output/cb-fine/cb.npz
RCR_CB_NPZ=output/cb-coarse/cb.npz python -m unittest tests.engines.binary_black_hole.test_orbit_wave
```

## E20：比较的是什么

* [Combi & Ressler 公布的程序](https://zenodo.org/records/10841021)，SHA-256 `3dbadbd5af50355a71378f2cb76053da61f453e66bb61696334ae394909b1f42`。仅从源码构建；沿用 [已有实验](../author_reference/README.md) 的 RK4 索引、空引用和 Boost 兼容修正，GCC 补标准头。上游 checkpoint 恢复分支存在编译警告，本例始终关闭 checkpoint，未验证续算。拒用随包可执行文件和人为合并外推。采用作者驱动的修正项组合（含 4PN；不等同完整所有自旋及辐射反作用项均到 4PN），改为质量比 36:29、沿 z 的 χ=(0.31,−0.46)、初距 12M、启用原偏心率近似。输入总质量长度 M=1476.62504 m，按程序 c=299792458 m/s 用 tc/M、r/M 转换，未使用外推脚本的另一套太阳质量常数。
* `TrajectoryProvider("et"|"pn15"|"cb4", cb=...)` 返回相同的 `state(t)` 和 `bodies(t)` 接口，后者可直接传入 Candidate。取相对位置极坐标，按牛顿质心拆分，速度与极坐标插值导数一致。ET 是穿刺点相对运动样条，不是 PN 混合轨迹；1.5PN 复用引擎原校准，含径向常数修正；CBwaves 用第一次向上穿过 ET 在 450M 的角速度确定时间平移，再匹配相位，不匹配半径。此处 6M 只作保守截断，不是物理 ISCO；CBwaves 超出约 745M 直接报错，不偷偷切换后端。
* `orbits.npz` 按 JSON 的列序给出相位、MΩ、x=|MΩ|^(2/3)、相对坐标间距；`orbits.png` 画相对 ET 的前三项。100–550M 每 1M 采样，1.5PN 和 CBwaves 的相位 RMS 差分别 0.0291、0.0857 rad，角速度 RMS 差约 2.41e−4、6.28e−4。CBwaves 步长减半、各自重新对齐后相位最大差 5.92e−10 rad。此差小不代表绝对时间精确，两个时移相差约 0.102M。两者均用同一 ET 锚点，坐标规范、初态和偏心率控制不同；不能推断低阶理论更优，暂不替换默认后端。

## E22：仅提取半径 100M 的 (2,2) 模

[Wardell、Hinder、Bentivegna，2016，Zenodo 155394 v1](https://zenodo.org/records/155394)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，ET GW150914_28。使用仓库 [衍生样本及提取约定](../../../engines/binary_black_hole/README.md) 的 3088 个原始曲率点；报告记录样本和上游归档 SHA-256。属于独立 NR 数据，**不是** ADM-SKS 的辐射预测。假定 Ψ₄ = d²(h₊−ih×)/dt²；未补负 m、未乘半径、未作多半径外推、未投影到探测器，不能从这一列验证绝对标定和符号。

[Reisswig & Pollney, 2011](https://doi.org/10.1088/0264-9381/28/19/195015)：双边复 FFT 乘 −1/max(|ω|,ω₀)²；ω 为角频率，取 0.04/M（低于主要旋近频带，非唯一物理选择）。前 160M 去掉初始脉冲，120M 半余弦上升，末 150M 下降。只分析 [320,1060]M。四阶中心差分反算 h″ 相对 Ψ₄ 的 L² 差约 2.46e−4；ω₀=0.03/0.04/0.05 和上升宽 80/120/160M 的组合导致 h 相对基线的差最高 1.98%。间隔加倍是直接抽点检查，不代表 NR 网格收敛。报告还给出假设延迟 100/108/116M 时，旋近段 300–700M 的 −d arg h/dt 与 2Ω 的 RMS 差；不是由数据确定的传播时间。仅有一个提取半径，径向系统误差未评估。

`psi4.npz`、`strain.npz`、`frequency.npz` 保留全网格及窗、分析掩码或频率；频率幅值低于各模峰值 1% 及其相邻点、端点标 NaN。`waveform.png` 为截取时段；`chirp.wav` 取 65 个太阳质量对应的物理时间、实部归一化、两端淡化，约 0.237 秒。已用复数正负频率和截止频率以下的已知分量检查积分；这不验证缺失模式、记忆效应或无穷远波形。
