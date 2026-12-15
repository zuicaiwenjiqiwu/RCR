# 固定星表的侧别对照

运行 `python -m rcr run wormhole render --config experiments/wormhole/cold_nebula/cold_only.json`。换用 no_nebula.json 对照。原始记录来自 wormhole-l3-stars10-cold-only 与 wormhole-l3-stars10-no-nebula。使用同一组固定索引，正负侧分别保留 535 和 541 颗背景星，负侧另保留照明星。

sky.positive 和 sky.negative 各自控制 nebula 与 star_fraction。sky.selection 相对当前配置解析。存在索引时核对数量和比例，直接使用索引。无索引时按固定种子选取。sky.retain_illumination 和 sky.retain_synthetic_haze 分别控制照明星及合成背景。
