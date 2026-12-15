# 第二阶段运行手册｜《越过视界》

本项目制作一段 45 秒、第一人称连续转头的 Kerr 坠落短片。默认关闭吸积盘，质量 430 万太阳质量、自旋 0.7、赤道内向轨道，起点 8 M、终点 0.8 M。**电影时间不是船上固有时**。第 26 个电影秒对应外视界，航行时间约 206.17 秒。不存在会发光或强制画面突变的视界材质。三向照明是预算可控的近似；未建立材料破坏模型。

## 运行顺序

从仓库根目录执行。环境沿用 [原工程安装流程](../../../deploy/slurm/flyby/DEPLOY.md) 的 Python 3.11.7、旧版锁定的 NumPy/OpenCV/Pillow、Blender 4.5.17、FFmpeg/ffprobe、Node 22 和中文字体。可先用 [环境与作业说明](hpc.md) 配置 Conda 或 PyOpenCL；没有 OpenCL 时，CPU 单帧仍可独立运行。图形界面不是必需条件。

~~~bash
git lfs install --local && git lfs pull && git lfs fsck
# 仅限已有且匹配的 bootstrap 环境；已有 Conda 用户不要重复激活
# source runtime/env.sh

python -m productions.beyond_the_horizon.validation.audit
python -m unittest discover -s tests -t . -p 'test_horizon*.py'
python -m productions.beyond_the_horizon.render --mode plan --profile test --output output/horizon-plan
python -m productions.beyond_the_horizon.render --mode single --profile smoke --frame 312 --jobs 2 --output output/horizon-smoke
~~~

上面四条 Python 命令分别独立复核、测试、导出 1080 事件的时间表、渲染过界帧。前两条需要的依赖详见各模块测试。单帧默认用 CPU；首次带舱室的调用会在独立目录运行 Blender 后台烘焙。设置 `RCR_BLENDER`、`RCR_FFMPEG`、`RCR_FFPROBE`、`RCR_FONT_SERIF` 为可用的程序或字体文件路径；Blender 默认 CPU，`RCR_DEVICE` 与光线后端是两个独立的设置。

### 选择画质

| 配置 | 电影输出 | 方向光线 | 照明全景及间隔 | 步长控制 / 上限 | 用途 |
| --- | --- | --- | --- | --- | --- |
| smoke | 128×72，12 fps | 128×72 | 64×32，每 12 帧 | 0.08 / 1200 | 接口冒烟 |
| draft | 480×270，12 fps | 每帧 240×135，线性上采样 | 128×64，每 3 帧 | 0.08 / 1200 | 快速预演，窗外不是原生 480×270 光追 |
| preview | 480×270，12 fps | 480×270 | 256×128，每帧 | 0.08 / 1200 | 全像素预览 |
| test | 960×540，24 fps | 960×540 | 512×256，每帧 | 0.04 / 2400 | 测试成片 |
| final | 1920×1080，24 fps | 1920×1080 | 1024×512，每帧 | 0.02 / 4800 | 制作规格，不等于已实渲验收 |

稀疏照明间隔只插值全景辐射，不插值世界线上的画面、HUD、相机姿态或参考光线。方向视线每帧重新求解，任何分辨率都不把黑洞画成屏幕空间圆形。帧号从零开始；代表帧共 15 张，包含两个侧窗以及越界前一帧、越界帧和后一帧。

~~~bash
# 显式 OpenCL；默认选 GPU，无设备会报错。开发机的 CPU ICD 验证可设 RCR_CL_DEVICE=cpu。
python -m productions.beyond_the_horizon.render --mode proof --profile test --backend opencl --precision fp64 --output output/horizon-test
python -m productions.beyond_the_horizon.render --mode full --profile draft --backend opencl --output output/horizon-draft
# 部分区间：第 620 至 627 帧；只计算物理，先不启动 Blender。
python -m productions.beyond_the_horizon.render --mode full --start 620 --end 628 --stage physics --profile test --backend opencl --output output/horizon-test
# 复用物理层，重做单帧 HUD / 调色，保存各图层。
python -m productions.beyond_the_horizon.render --mode single --frame 624 --profile test --backend opencl --output output/horizon-test --stage composite --blue-grade .48 --layers
~~~

完整的 `--mode full` 会在所有帧通过校验后编码音视频，无须再调接口。分区间顺序跑完之后，统一用相同的 profile、后端、调色、图层选项及输出目录执行 `--mode encode`；若各段的合成参数不一致，需先用统一参数 `--mode full` 续跑。请勿同时写同一目录，输出只能位于本仓库 `output/` 的子目录中。损坏的成片帧或物理层会重新计算；`--stage composite` 严禁重追缺失光线。物理参数或实现变更时另开目录，不能直接改旧清单。

## 验收与文件

- 成片文件按配置分别为 `smoke_video.mp4`、`preview_video.mp4`、`test_video.mp4`、`final_video.mp4`。另有不带舱体和 HUD 的 `physics_only_video.mp4`，以及 `panorama_video.mp4`。两个辅助视频采用固定的显示变换，并非原始物理值；数据分析请读 EXR。
- `validation.json` 记录三个视频逐流尺寸、帧数、时长、SHA-256 和光线终止状态统计。封装正确不代表数值收敛或摄影质量。请检查 `diagnostics` 是否含步数耗尽／失败状态、关键区域是否闪烁、左右侧窗方向及过界附近帧。未通过这些检查前不做最终交付。
- 完整流程不自动向交我算提交任务，也不把预演文件冒充正式成片。另见 [集群脚本及计量口径](hpc.md)。计划外的 4K、多节点并行、材料失效和内视界后的物理不在当前验证范围内。

## 任务对应

| 任务 | 实现与检查 |
| --- | --- |
| T00 | [工程审查](architecture.md)、[接口与诊断](interface_specification.md)、[旧基准与独立复核](baseline_report.md) |
| T01–T05、T09 | [度规、世界线、标架、光线、光谱和潮汐](physics_validation.md) |
| T06、T11 | [全景、精度对照、作业与重试](hpc.md) |
| T07 | [三窗舱体、独立烘焙与资源](cockpit.md) |
| T08、T10 | [HUD、音轨、分层与分镜](cinematic.md)，入口 `productions.beyond_the_horizon.render` |

## 导出四份运行报告

全片编码完成、作业监控退出后，执行 `python -m productions.beyond_the_horizon.validation.report --output output/horizon-draft`。它核对本次清单与三部 MP4 的散列，从帧状态、诊断数据和计时记录生成 `physics_validation.md`、`performance_report.md`、`rendering_report.md`、`technical_documentation.md`。若缺少监控作业，GPU 和 RSS 等列留作未测。交付时把这些文档与本目录中的 `production_config.json`、`validation.json` 及 MP4 一起保存。此命令会更新同名报告，手工批注请另存。
