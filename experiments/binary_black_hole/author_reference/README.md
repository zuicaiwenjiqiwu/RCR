# Combi–Ressler 公开代码的 CPU 对照

[公开包](https://zenodo.org/records/10841021)的默认示例与[论文](https://arxiv.org/abs/2403.13308)的具体测试配置须区分。本实验覆盖 CBwaves、作者并合外推及 SuperposedBBH.c。未运行 Mathematica 代码生成、Einstein Toolkit、AHFinderDirect、流体演化、约束残差或论文图表复现。

## 复跑

将公开包 public_repo.zip 放入 output/bbh-hybrid/，脚本核对 SHA-256 后才解压运行。仓库根目录执行，最后一个参数使用未创建的目录。

~~~sh
python -m pip install numpy==2.2.6 scipy==1.16.2 h5py==3.16.0
python -m pip install ziglang==0.13.0 --target runtime/bbh-reference
python experiments/binary_black_hole/author_reference/run.py output/bbh-reference/recheck
python experiments/binary_black_hole/author_reference/compare.py output/bbh-reference/recheck
~~~

最后一条仅重做对照。目录内保留源文件、构建副本、动态库、ini、日志、原始 dat、外推 h5 和 comparison.json。Windows x64、Python 3.13.5、Zig 0.13.0、双精度、关闭 FMA 收缩。Linux 未试。两次独立运行 dat 的 SHA-256 均为 3b76079418b88a78b626330dc8783d36ae05882dae32ea11ab115072851f2800。

## 接口与修正

- 原始 SuperposedBBH.c 未改。tensor.h 提供缺失的 Cactus 参数和数组下标，质量调整取一，两洞 buffer 与 cutoff floor 取零，保留作者在局部欧氏半径小于 Kerr 长度时沿 z 改点的处理。坐标顺序为 $(t,x,y,z)$，号差 $(-+++)$。这些参数是复现假设，未获得作者具体运行参数。
- 原版 RK4.h 的 set 在最后一次迭代访问 componentNames[95]，Windows 实测访问冲突。副本仅限制索引上界，保留 i+1 偏移，因为 s1x 在名字表的下标为 45，物理状态下标为 44。首行确认两自旋均为 $(0,0,0.9)$。六个空引用替换为已有 obs。Windows 空设备改为 NUL，独立 include 路径避免 VERSION 遮蔽标准头，定义圆周率，string.hpp 仅兼容检查点读取的单字符拆分，本例未用续算。驱动指定新编译程序、检查退出码，固定 NumPy 种子 0。没有运行包中预编译程序。
- 使用作者原有质量和时间常数，未重新标定。默认总质量一太阳质量，等质量，初距 $40M$，RK4 步长 $10^{-6}$ s，开启原配置含 4PN 的修正，终止下限 $2M$。HDF5 采用 H 坐标，过渡由最后 1% 的 PN 时间触发，起点间距约 $11.49M$。因此不能当作间距 $3M$ 触发的独立论文测试。

## 结果与边界

PN 共 1,253,476 行，外推后 1,254,475 行。末态 $M_f/M=0.9071773$，$\chi_f=0.9304585030601232$，由作者拟合给出。自旋平行导致 trajectory_tools.py 第 231 行的反冲方向出现 0/0，作者回退得到零反冲。时间严格递增，20 列输入全部有限。脚本还将三个反冲标量都写成 x 分量，非零反冲时不可沿用本结论。

固定 6 个时刻，每时刻以 NumPy 种子 42 的相同 64 点对照 RCR 的 kerr_term 叠加和 C 输出。点在 $x,y\in[-12,12]M$、$z\in[1,13]M$，避开内部改点。384 个事件最大分量绝对差 $2.4981\times10^{-16}$ 以内，C 的对称误差为零，全部 $\det g<0$。两端共享同一轨道输入，仅检验对齐自旋的张量实现。

近场单独调用作者 C，在 $z=0.125M$、$[-3,3]^2 M^2$ 的 $48^2$ 单元中心扫描，包含内部改点。按外推后实际中心距离选最近样本。

| 距离目标 / M | 零起始行号 | $\det g\ge0$ 点数 | 最大行列式 |
|---:|---:|---:|---:|
| 5 | 1247123 | 46 | 0.35497 |
| 4 | 1247709 | 104 | 0.76086 |
| 3 | 1248327 | 166 | 1.46248 |
| 2 | 1249006 | 100 | 4.87157 |
| 1 | 1249828 | 2 | 0.16174 |

作者公开实现本身即可产生号差异常。网格计数依赖切片和内部处理，未做分辨率收敛，不能据此判断异常区位于视界内外。
