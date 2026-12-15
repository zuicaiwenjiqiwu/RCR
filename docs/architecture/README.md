# 组件和任务协议

平台只读 engines/*/engine.json 与 productions/*/production.json。组件名等于目录名，使用小写字母、数字和下划线，全局唯一。清单 schema 分别为 rcr.engine/1、rcr.production/1。runtime 为 python 时使用 module，为 node 时使用 script，原生程序用 executable，并支持 --version。可用 --executable 或 RCR_<大写组件名>_EXECUTABLE 选择独立程序。

每个任务声明 defaults、outputs，按需声明 paths、required、choices、flags、negatable、sources、environment 和 resume。defaults 使用点分键，标量类型跟随默认值。paths 是文件参数键，配置中的路径相对配置所在目录解析。sources 是仓库内该任务额外使用的目录或文件。environment 列出影响计算的非敏感环境变量。outputs 是必须存在且非空的相对文件匹配模式。

[示例清单](../../engines/wormhole/engine.json)与[实验输入](../../experiments/wormhole/cold_nebula/cold_only.json)配套。输入 schema 为 rcr.task/1，声明 engine 或 production、task、parameters、execution 和可选 name。制作项目 task 为 produce。默认值由配置覆盖，最后应用可重复的 --set key=value，数值及布尔值按 JSON 解析。未知参数报错。--dry-run 仅校验清单、输入和命令，不启动求解器。专用物理范围由引擎校验。

任务进程从仓库根目录启动，接收 --output 和参数。点分键默认取最后一段并把下划线转为连字符，flags 可重命名或设为 null。布尔真传开关，negatable 中的假值传 --no- 前缀。零退出且必需结果存在才记录成功。

## 运行目录

平台在 output/engines 或 output/productions 下建立独立运行目录。config.json 是完整任务参数，inputs.json 记录源文件、资产和环境，run.json 记录 Git、命令、状态、耗时及结果哈希。原生文件在 results，进程日志在 logs，checkpoints 供任务保存进度。平台目录锁与引擎内部结果锁分离。

使用原命令加 --resume 和运行目录。配置、源码、资产或环境指纹发生变化时拒绝复用。完成的任务逐文件验证，损坏时拒绝复用。中断任务仅在支持续算的任务中复用非空结果。历史任务保留原提交或复现包和目录。

任务可用 conditional_outputs 声明特定参数组合的必需结果，when 全部匹配时一并检查 files。Python 运行环境记录解释器和可见包版本。设备选择以及需要追踪的程序、环境文件通过 environment、programs 和 environment_files 声明。只列出非敏感环境变量。

组件可用 tests 与 test_pattern 指定 unittest 目录与筛选模式。非 Python 测试可通过清单的 test_command 指定参数数组。新增模块的测试仍须在全套测试入口可发现。
