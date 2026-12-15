# 双侧天球与虫洞

使用[依赖清单](requirements.txt)。运行 `python -m rcr run wormhole render --config experiments/wormhole/baseline/preview.json`。参数详见[静帧手册](../../docs/guides/wormhole/README.md)和[清单](engine.json)。底层入口为 `python -m engines.wormhole.rendering.cli --help`。

当前旋转模型采用 $R^2=1+l^2$、$\omega=2J/R^3$。正径向速度指向增大的 $l$。模型范围和验证见[方程记录](../../docs/research/EQUATION_REGISTRY.md)。输出 PNG 和 report.json，开启 execution.diagnostics 另存 NPZ。linear_hdr 为像素积分，direction、g、universe、status 为中心光线，coverage 依次保存负侧、正侧、无效样本占比。默认 RGB 不做光谱迁移。

[冷色实验](../../experiments/wormhole/cold_nebula/README.md)展示两侧独立星云、索引、照明星及弥散光。
