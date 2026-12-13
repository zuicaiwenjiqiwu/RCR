# 飞船外景前景层

这是《掠过黑洞》的独立近景飞船层。背景黑洞请由 RCR 另行计算；本场景不生成背景，也不把表演式飞船轨迹作为 Kerr 测地线。飞船本体是 Blender 中可编辑的压力舱、散热器、动力舱与支架。青蓝天光用两个固定方向的电影照明近似，灯的强弱可以重新匹配 RCR 外景。

```powershell
& $env:RCR_BLENDER -b --factory-startup -t 3 --python-exit-code 1 -P path\to\flyby_ship.py -- output\ship render --width 480 --height 270 --samples 8 --first 0 --last 167
```

- 输出 `output/ship/flyby_ship.blend` 和 `output/ship/frames/0000.png` 至 `0167.png`，480×270、24 fps、Straight RGBA、Standard/sRGB。 `build` 只保存 Blender 项目，`still` 渲示例第 0、84、167 帧。
- 调节 `--width --height --samples` 可改变渲染预算；终渲可先抽查高分辨率帧再整段渲染。`--first --last` 均含端点。交付验证使用 Blender 4.3.2。
- 改脚本中飞船飞行架的四个关键帧可调方向、横移、下移、轻微滚转和视尺度；外景弧线必须独立由 RCR 相机/光源设置控制。PNG 背景保持透明，建议把飞船和 RCR 背景转换到线性空间后用 Straight Alpha 合成。
