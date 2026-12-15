# 开发与验证

从仓库根目录运行命令。Python 平台只使用标准库。各组件独立声明依赖，使用独立虚拟环境可避免不同项目的 NumPy 固定版本冲突。Node.js 需要 22.2 或更新版本。Blender 资产使用 Git LFS。

1. 用 `git status --short` 检查现有工作。阅读[开发规范](AGENTS.md)、[任务协议](docs/architecture/README.md)和相关 README。
2. 分开提交文件迁移和算法变更。保留物理约定、接口和数据协议，变更时提供原始输入、对照和误差分析。Python 使用四空格，JS 使用 ES modules，Shell 文件保持 LF。
3. 使用 [引擎模板](templates/engine/README.md) 或 [制作模板](templates/production/README.md) 增加组件。检查 `python -m rcr list` 和 `python -m rcr info <id>`。
4. 新增 unittest 测试时在测试子目录放置 __init__.py，避免 discover 漏测。JS 测试使用 node:test。
5. 提交前记录已执行命令、环境、通过与跳过项，运行 `git diff --check`，检查暂存文件及大资产。

## 命令

```sh
python -m rcr test kerr
python -m rcr test kerr_infall
python -m rcr test wormhole
python -m rcr test all
python -m unittest tests.integration.test_extension
bash tests/deployment/test_wrappers.sh
```

完整套件需要 NumPy、SciPy、Pillow、OpenCV（支持 EXR）、Node、FFmpeg 和 ffprobe。Kerr 设备对照依赖 PyOpenCL 和可用 OpenCL 设备。跨视界设备测试显式设置 RCR_TEST_OPENCL=1，多设备设置 RCR_CL_MATCH。RCR_TEST_CELL、RCR_TEST_CANOPY、RCR_TEST_SPHERE 指向各自的 Cycles 图集目录，平滑度测试建议使用宽 2048 图集。Slurm 集成在 Linux 运行。
