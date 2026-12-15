# 部署

从仓库根目录运行。参见[本地准备](../../deploy/local/README.md)、[飞掠环境](../../deploy/slurm/common/ENVIRONMENT.md)、[飞掠作业](../../deploy/slurm/flyby/DEPLOY.md)、[跨视界作业](../architecture/horizon/hpc.md)和[冷蓝制作](../../productions/cold_blue/README.md)。

以下 Bash 命令仅输出提交方案。

```bash
RCR_DRY_RUN=1 bash deploy/slurm/flyby/submit.sh proof
RCR_DRY_RUN=1 bash deploy/slurm/beyond_the_horizon/submit.sh single 72
RCR_DRY_RUN=1 bash deploy/slurm/cold_blue/submit.sh
```

接入新集群时检查分区、CPU/GPU 配额、时限、容器绑定及日志目录。真实提交前核对输入和已有作业。
