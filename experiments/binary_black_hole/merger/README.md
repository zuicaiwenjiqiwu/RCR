# E19 第一轮：冻结 ADM-SKS V1 与合并过渡参数协议

在同一个近似时空族内比较过渡参数。**不是**求解爱因斯坦场方程，也不改默认 `probe`、原始 SKS 或 ADM-SKS V1。构造参照 [Combi & Ressler，§II.4](https://arxiv.org/html/2403.13308v2#S2.SS4)；本实验的时间窗、独立通道和速度规则不是论文的物理合并条件。

- 固定 V1：Git `26a2ca5c03c2a26f2fff70cb0ea15e4ae0c1acfc`；`Candidate(model="adm", start=-8, end=3)`，使用原五次权重与原独立 boost；保留 SKS 作比较。样本 SHA-256：`c598e92a519b372c1a6dfcf532b74bb36e0310a47ab366ffdd21603aaf8e377e`。样本归档与引用见[引擎说明](../../../engines/binary_black_hole/README.md)。
- 单位 $G=c=M=1$、笛卡尔坐标、号差 $(-+++)$；窗口相对共同视界首次正面积采样时刻 $t_c=898.711912089024M$。该时刻只作对齐锚点，本模型不因此被认定在该时刻存在共同视界。
- 只改变四组窗口（质量、Kerr 长度、中心、boost），每组可取五次、七次或归一化指数 bump。窗外严格固定在端值；所有通道完成后，调用与基准相同的单 Kerr。$W'$、$W''$ 的缩放分别为 $1/\Delta t$、$1/(\Delta t)^2$。
- 独立 boost 保留 $\mathbf v_{\rm boost}=(1-W_v)\mathbf v$。显式实验分支采用 $\dot{\mathbf c}_{\rm new}=(1-W_c)\mathbf v-\dot W_c\mathbf c$，仅使用七次或 bump 中心窗，避免 boost 在端点失去二阶连续性。该分支仍采用瞬时 Lorentz boost，不等于使用了完整时变坐标变换。超光速候选拒绝，不裁剪速度掩盖问题。

## 复现

在仓库根目录运行：

~~~sh
python -m pip install -r engines/binary_black_hole/requirements.txt
python -m rcr test binary_black_hole
python -m experiments.binary_black_hole.merger.protocol output/e19-round1
~~~

输出 `protocol.json` 与 `slices.npz`，包含 8 组（含固定基线和等价控制）、6 时刻、3 个离开赤道的切片，每切片默认 $9^2$，三档中心差分半宽 $0.02,0.01,0.005M$。JSON 同时记录各自有效和全候选、全档共同有效的统计；NPZ 保留逐点掩码。对有限差分误差，查看相邻档差值，不把单一细网格读数视作连续极限。新环境重跑时用未存在的输出目录。

首轮冒烟实跑所有 6 个时刻各有 243 个全档共同有效点，新配置的五次等价控制与冻结 V1 的曲率输出完全相同。在 $898M$、最细档，$M^2|R|$ P95 由固定 V1 的 0.0526 变为窄窗的 0.1681；七次窗为 0.0652。**更高的端点光滑阶数并不保证曲率残差更低。** 切片不是视界外掩码，也不是体积统计；共同视界、光学稳定性和代表域加密是第二轮的工作。这里不据此确定生产窗口或对照完整数值相对论精度。
