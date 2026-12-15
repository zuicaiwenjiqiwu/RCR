# 《时空的回响》｜E43、E44、E47

从仓库根目录运行 `python -m unittest tests.engines.binary_black_hole.test_film_scene -v`。
本模块只负责相机射线、背景、可选波形图层和声化。传输内核、加密判定、曝光和剪辑在调用端。
下例导出完整声轨和一张透明图层，不需要 GPU：

```python
from experiments.binary_black_hole.film_scene import overlay, soundtrack
from PIL import Image

print(soundtrack("output/scene/h22.wav"))
Image.fromarray(overlay(28., 1920, 1080)).save("output/scene/h22.png")
```

## E47｜40 秒、24 fps、960 张独立画面

每帧取 `time_at(i/24)`，第 960 帧只是插值端点，不写入影片。没有用视频变速替代光线追迹。

| 影片秒 | 坐标时刻 M | 机位 (x,y,z)/M | 水平半幅 tan(FOV/2) | 镜头意图 |
|---:|---:|---|---:|---|
| 0 | 450 | −1.60, 11.70, 3.40 | 1.02 | 稍高处看见两个盘，给背景和轨道留空间 |
| 15 | 800 | −0.10, 11.00, 2.75 | .96 | 贴近轨道面，双盘相互透镜 |
| 23 | 875 | .26, 10.80, 2.52 | .93 | 越过中线，两个盘在投影中靠近 |
| 28 | 895 | .36, 10.72, 2.50 | .90 | 放慢坐标时间，看共同发射结构形成 |
| 30 | 898 | .39, 10.71, 2.50 | .895 | 停留在模型分歧较大的阶段，不加闪光 |
| 34 | 910 | .55, 10.72, 2.54 | .88 | 等待过去光锥上的双盘余像消退 |
| 40 | 940 | 1.10, 11.20, 3.00 | .91 | 从另一侧缓缓抬升拉开，留出振铃尾音 |

影片秒到坐标时刻用单调 PCHIP；位置与半幅对坐标时刻用自然三次样条。相机不是自由落体。
每一时刻先取路径切向量 (1, dx/dt)，按局部度规归一化，再将指向原点的参考矢量、横向和上向投影到相机静止空间并正交化。
用未来指向的 k = u − n 发射，−k·u = 1，再向过去积分。此处 u 是运动观察者，不是法向 Euler 观察者；
因此不能沿用静止屏幕的单位 Euler 能量测试。`camera(model,t,width,dx,dy,row,col)` 可按稀疏像素取子样，偏移量单位为像素，右、下为正。

在 V1 和 15M 两个窗口分别抽查全部 960 个时刻，最大标架正交误差 6.67×10⁻¹⁶ 以内，
最大 Euler 局域速率约 0.19904 c，最小 −g(v,v) 约 0.79926（未归一化切向量），
坐标半径在 11.000–12.289 M 内。有限采样不是对连续区间的形式证明。复核：

```python
import numpy as np
from experiments.binary_black_hole.film_scene import time_at, frame_at
from experiments.binary_black_hole.film_scene.observer import _path
from experiments.binary_black_hole.disk_transfer.run import SAMPLE, Orbit, Candidate, tetrad

for start in (-8., -12.):
    model = Candidate(Orbit(SAMPLE), "adm", start=start)
    rows = []
    for t in time_at(np.arange(960)/24):
        x, e, _ = frame_at(model, t)
        g = model.metric(t, x)
        v = np.r_[1., _path(t, 1)[:3]]
        gamma = -tetrad(g)[0] @ g @ e[0]
        rows.append([abs(e @ g @ e.T - np.diag([-1,1,1,1])).max(),
                     np.sqrt(1-gamma**-2), -v @ g @ v, np.linalg.norm(x)])
    print(start, np.min(rows, axis=0), np.max(rows, axis=0))
```

## E43｜背景的几何意义

`background(values, status)` 只读取 status=1 的有限球交点（三个坐标在 13:16），其余返回零背景，
**不删除前景盘的辐射**。无效光线必须由上层单独拒绝，预算用尽也不等于捕获。
交点位置归一化后按经度和 sin(纬度) 双线性采样固定的等面积纹理；无逐帧随机数或屏幕扭曲。
同一球面包含 15,400 个固定种子的程序化星点和六个尺度的三维噪声云带；
它们不是天文星表，也不是经宇宙学红移校准的远场，更不是无穷远的方向。
透镜随背景球交点变化。极区、临界环和稀疏子像素星点仍可能欠采样。
必须先在线性空间相加（盘 RGB + 背景），再做子像素平均，最后固定曝光转 sRGB。

## E44｜引力波不是合并闪光

原数据：[Barry Wardell、Ian Hinder、Eloisa Bentivegna（2016），Simulation of GW150914 binary black hole merger using the Einstein Toolkit](https://doi.org/10.5281/zenodo.155394)，
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。沿用 [E22](../orbit_wave/README.md) 的压缩样本和双重 SHA-256 核对，
对 100 M 提取球 Ψ₄ 的 (2,2) 模做双边固定频率积分（截止角频率 .04/M）。只有一个半径、一个模；
**这是独立的数值相对论模拟，不是本帧 ADM-SKS 辐射预测，也不是引力波探测器实录**。

变换：取提取时刻 = 相机坐标时刻 + 108 M 作展示性对时，不声称测得传播延迟。
峰值在提取时刻 1003.341 M。可选 RGBA 图层独立显示最近 160 M 的归一化实部。
为让 40 秒时间轴上的变化可听，声化采用 f/Hz = 700 × (−d arg h₂₂ / d(t/M))，
对该频率累积音频相位，加入 2–4 次谐波与轻微立体声差异；
音量随归一化幅值的 0.72 次方变化并首尾渐变。声化不是原波形按物理时间播放。
实测基频 49.09–387.71 Hz，48 kHz 双声道，各 1,920,000 个样本，16 位 PCM 峰值 24,300。
发布时请保留上述作者、数据 DOI、许可和改编说明；`soundtrack` 返回可序列化的来源和转换记录。
