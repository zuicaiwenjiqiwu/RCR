# 虫洞引擎静帧手册

以下命令演示直接入口。需自动保存输入指纹和完整运行记录时，请用[平台入口](../../../README.md)。

## 运行与调参

在仓库根目录使用 Python 3.12（Win/Linux 的指令相同，Windows 可以用 `py -3.12`；本轮验收在 Linux CPU）：

```bash
python -m pip install -r engines/wormhole/requirements.txt
python -m engines.wormhole.rendering.cli --scene all --width 512 --height 288 --samples 3 --refine 5 --hfov 102 --yaw 2.0 --output output/v2-stills --diagnostics
python -m engines.wormhole.rendering.cli --scene nebula --side -1 --width 512 --height 288 --output output/v2-cool
```

也可分别运行 `--scene stars|nebula|wormhole`。典型参数：
- `--side +1|-1` 选直接看的天球，只影响 stars/nebula，不在虫洞视图中硬切换两端。
- `--l` 观察者带符号径向距离、`--spin` 简化旋转参数、`--beta` 相对局部正交系的径向速度；`--yaw/--pitch` 以度输入，只改视线。
- `--metric teo|ellis|dneg` 选参考模型。Teo 是简化旋转 Ellis 型，不是论文原例；Dneg 可用 `--dneg-half-length` 和 `--dneg-width` 改半长与过渡宽度。具体适用范围见实现。
- `--samples 2 --refine 4` 表示普通像素 4 条光线、加密像素 16 条，不是每像素 2 或 4 条。张角变化和宇宙 ID 变化触发加密；`--refine 1` 关闭加密。
- `--no-nebula` 只从虫洞图移除星云；`--scientific` 不加光学 PSF/眩光，`--diagnostics` 另保存未经显示映射的线性浮点 NPZ。同时保存源天球方向、端号、频移、状态及每像素分支覆盖率。PNG 仍用于显示，不是测量辐亮度的原始数据。
- `--glare` 可选光学散射翼，默认不加。曝光 `--exposure` 是统一 EV。默认 RGB 不模拟有色谱移；`--radiance bolometric` 是用 g⁴ 做灰度响应对照的近似，不是用 RGB 恢复真实发射光谱。已实现并测试 `engines.wormhole.spectrum.shift_vacuum`，后续可接入实际频谱和传感器波段。

`report.json` 记录配置、SHA256、分支与状态计数、加密像素和频移范围。边缘混合发生在**像素积分**：每条子光线先查各自天球，再按面积累加颜色。禁止把两个宇宙的方向平均后查同一张贴图；未解析的光线仍标为未解析，不算吸收或跨越。

## 可选：使用真实星表

默认两端是固定种子的合成星场，**不声称是 Gaia 观测天空**。如需真实 A 宇宙，可从 [ESA Gaia Archive](https://gea.esac.esa.int/archive/) 查询（本次云端尝试实取返回了 HTML，未将它当作星表提交）：

```sql
SELECT source_id, ra, dec, phot_g_mean_mag, bp_rp
FROM gaiadr3.gaia_source
WHERE phot_g_mean_mag <= 7
```

将 CSV 放在忽略目录，再加 `--catalog runtime/gaia-bright.csv`。保留必要的 [Gaia 数据署名与使用条款](https://www.cosmos.esa.int/web/gaia-users/license)；B 仍为合成。导入按 G 波段统一使用相对通量，颜色是宽带近似；未执行跨星表匹配、亮端完备性修补或真实相机光谱标定。此参数与 `--magnitude-limit`、`--star-sigma` 分别控制星表来源、筛星与角度重建尺度。不要把星表打进引擎代码提交。

## 接口

```text
相机针孔 + 局部速度 → physics.trace → (端号, 方向, g, 终止状态)
                                      ↓
                    端号一致性 + 局部角差适应性采样
                                      ↓
                 Sky：同一方向但按宇宙读独立的星点、体辐射
                                      ↓
                  线性 RGB → 单次 PSF → 曝光 → 显示映射 → PNG
```

分辨率、模式和 RNG seed 固定即可重渲；本过程不依赖视频编码器、Blender 或远程 GPU。星云是遵循发射/吸收及近似散射模型的合成场景，非观测重建。未验证不同 GPU 或跨平台逐字节相同，后续要另做。研究与参考见 [Phase 0](../../research/README.md)，实验状态见 [验收表](VALIDATION_CHECKLIST.md)。
