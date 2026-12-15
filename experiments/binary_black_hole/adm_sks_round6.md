# ADM-SKS V1.4：从成像诊断到《时空的回响》样片

以第五轮 `ecf23488` 为基准。保留冻结 V1 作研究对照；15M 过渡窗口只作为电影候选，未用数值相对论光学数据证明它更准确。未扩大 V2 参数搜索。

- **盘与天空**：盘是给定气体速度和发射处方的光薄、全频相对亮度积分，不是 GRMHD 输出，也不是实际光谱。冷色星空贴在有限背景球上，只有真正到达该球的光线才读取天空。未决光线保留已经积分的前景盘光，不能用黑色像素反推物理捕获；E48 输出未决权重。
- **镜头**：是连续、类时的规定观察者路线，而不是求解出的自由落体轨道。片长 40 秒、24 fps，片内时间到坐标时间的映射与 NR 音频艺术时间处理均不同于真实事件的物理时长。
- **引力波**：声轨由已提取的 NR 主模变换而来，不是引力波的原声，也不是该近似度规计算出的远场波形。诊断图层单独开关，不靠人为合并闪光叙事。

## 端到端复现

仓库根目录，Python 3.11+，NumPy、SciPy、Pillow、PyOpenCL；系统安装 NVIDIA OpenCL、FFmpeg（含 libx264）及 ffprobe，确保在 PATH。

```bash
# 单机完整预演，每帧完成后落盘，重跑同一命令会验证并续算。
python -m experiments.binary_black_hole.film_pipeline.run output/r6-preview \
  --match 5060 --width 160 --encode

# 同一分辨率或不同风格的视觉诊断。选择不同目录，避免覆盖与混用。
python -m experiments.binary_black_hole.film_pipeline.run output/r6-wave \
  --match 5060 --width 256 --wave-overlay --start 719 --stop 722

# A100 MIG 短基准，默认预演、不提交；登录并确认分区限额后才加 --submit。
bash deploy/slurm/binary_black_hole/e46.sh

# E49 超算全片用普通 a100 队列。smoke 模式只追迹 3 帧，不编码。
bash deploy/slurm/binary_black_hole/e49.sh --dry-run output/r6-hpc full
bash deploy/slurm/binary_black_hole/e49.sh --dry-run output/r6-hpc-smoke smoke
# 真正提交时把 --dry-run 改为 --submit。按需设置 RCR_E49_LIMIT。
```

单机预演默认单中心采样、固定曝光、80M 回溯预算与 0.25M 步长。它不是逐像素收敛的成片；不要据此推断高分辨率边缘已经收敛。E45/E48 使用独立亚像素重追迹而非后期模糊。正式全片不向调试分区批量投递；学校的 [GPU 节点说明](https://docs.hpc.sjtu.edu.cn/job/dgx.html#debuga100) 与 [队列速查](https://docs.hpc.sjtu.edu.cn/job/partition.html) 时限说法不同，提交前以 `scontrol show partition debuga100` 和账户 QOS 为准；E46/短测试只申请 15 分钟。

`frames/` 每帧保留 PNG + JSON。配置、代码和数据来源指纹变化时必须换目录。相同指纹复跑会重新核对 PNG 校验和、尺寸及计数，坏帧重渲。编码要求 960 个无数值错误的帧，FFprobe 检查 40 秒、24 fps、H.264/AAC，FFmpeg 再完整解码两条流。单目录同一时间只启动一个写入作业。输出和逐帧缓存不要提交。

## 实验与范围

| 实验 | 本轮完成情况 |
|---|---|
| E40 薄盘积分 | 在 450M、96×54 的对照中，同步长改用支撑区子求积，相对细步长参考，逐像素最大 8 位码值误差 11→1，P99 由 6→1；总强度误差没有改善。它不是全分辨率逐像素误差保证。见[口径和实验记录](disk_transfer/film.md)。 |
| E41 长时辐射 | 两模型、六时刻、32×18 同角度比较 80→160→240→320M。后续采样段未得到新增天空命中或盘光；不是完整剩余光路上界，也没有把未决项改成捕获。 |
| E42 发射过渡 | 用有界连续的螺旋谐波和径向/垂向包络消除相位断缝，取消指定的合并振幅突增；可分别关闭纹理与频移加权对照。 |
| E43 / E44 / E47 | [电影场景、出处和脚本](film_scene/README.md)。960 个相机采样时刻在两个度规窗口均通过类时和正交检验；星云、恒星是共享的程序化天幕；声化为独立 NR 主模。 |
| E46 A100 MIG | 短测试入口和预演已验证。现有 SSH 不支持免交互登录，实际未提交。E46 先测 E39 FP64 一致性后测两帧，RTX 结果不代替 A100 数据。 |
| E49 预演 | 电影输出和 Slurm 脚本分开验证；本机 GPU 与交我算实际运行状态单独列出。 |

### E50：独立视界敏感性检查

`python -m experiments.binary_black_hole.round4_horizon.e50 output/e50.json`。保持 V1 和 CFL，终面椭球半径按同一比例改变 ±0.5%，检查负区 6/26 邻接均有两个分量且外边界为正的第一个采样时刻。0.25M 为采样间距，输出是固定网格诊断，不是事件视界位置或拓扑证明。原始切片计数见 [E50 JSON](round4_horizon/e50_seed_sensitivity.json)。它不为电影出口生成捕获掩膜。

| 网格 | 终面 ×0.995 | ×1 | ×1.005 |
|---|---:|---:|---:|
| 20³ | 885.00M | 885.00M | 884.75M |
| 26³ | 883.75M | 883.75M | 883.75M |
| 32³ | 至 883M 未检出 | 至 883M 未检出 | 至 883M 未检出 |

网格变化对首次检出的影响大于这组小幅种子扰动。不能从“细网格未检出”推出没有分裂。

## 自动验收

云端 `python -m rcr test binary_black_hole` 含 PoCL：106 项运行，105 通过、1 跳过。全仓库 CPU 回归：182 项运行，167 通过、15 跳过；使用带 OpenEXR 支持的 OpenCV 4.11，开启 `OPENCV_IO_ENABLE_OPENEXR=1`。另以 PoCL 实追迹 898M 附近三帧，验证了单独的引力波叠层和连续序列输出。
