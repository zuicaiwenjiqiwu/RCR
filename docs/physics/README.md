# 物理约定

| 模型 | 单位、状态和边界 | 验证 |
|---|---|---|
| [Pyro](../../engines/pyro/README.md) | 常密度 MAC 网格，浮力、燃料与热量代理场 | [单瓣沉积与压力投影](../research/fire_lotus/E01_E02.md) |
| [Kerr 外部](../../engines/kerr/README.md) | $G=M=c=1$，入射坐标，ZAMO 局域速度，观察者限外视界以外 | 轨道、标架、辐射及光线终态 |
| [跨视界](../../engines/kerr_infall/README.md) | Kerr–Schild 笛卡尔坐标，积分世界线并平行移动局域基，使用配置中的终止半径 | [独立验证](../architecture/horizon/physics_validation.md) |
| [虫洞](../../engines/wormhole/README.md) | $G=c=b_0=1$，带符号径向固有距离，光线反向追至两端天球 | [公式与来源](../research/EQUATION_REGISTRY.md) |

相对论引擎采用 $(-+++)$，检查 $u^\mu u_\mu=-1$ 与 $k^\mu k_\mu=0$。区分观察者固有时、坐标时和影片秒数。频移按 $g=\nu_{obs}/\nu_{em}$ 记。引擎内部状态码的含义分别以各引擎定义为准。
