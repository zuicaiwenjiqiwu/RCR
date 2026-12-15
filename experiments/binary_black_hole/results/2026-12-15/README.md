# 双黑洞实验数据 · 2026-12-15

[物理结论与限制](../../../../docs/research/binary_black_hole/causal_results.md) · [复跑命令](../../causal/README.md) · [SHA-256 清单](manifest.json)

此快照保留 47 个实验结果、3 份环境记录和默认 probe 的 4 个输出。原始归档和编译环境留在本机。轨道和曲率模式来自 [GW150914 模拟数据](https://zenodo.org/records/155394)，作者为 Barry Wardell、Ian Hinder 和 Eloisa Bentivegna，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。[引擎文档](../../../../engines/binary_black_hole/README.md)说明抽样和变换。

| 实验 | 输出 |
|---|---|
| 默认 SKS 光线 | [轨道、四动量、曲率模式及验证](probe/) |
| 作者 CPU 复核 | [原示例](bbh-reference/comparison.json) · [同轨迹近场](bbh-causal-fields/c_control.json) |
| E01–E06 | [解析极限](bbh-causal-sphere/limits.json) · [号差](bbh-causal-fields/scan.json) · [约束](bbh-causal-fields/constraints.json) · [差分加密](bbh-causal-profile/refinement.json) |
| E07–E08 | [曲面拟合与反向生成元](bbh-horizons/) · [面积](bbh-causal-nr/radial_area.json) · [中点固定步长](bbh-causal-optics/midpoint.json) · [自适应复核](bbh-causal-optics/adaptive.json) |
| E09–E12 | [连续性](bbh-causal-fields/continuity.json) · [光线束与终态](bbh-causal-sphere/) · [透镜差异](bbh-causal-sphere/lens.json) · [参数敏感性](bbh-causal-fields/sensitivity.json) · [数值模拟对照](bbh-causal-nr/nr.json) |

![三种度规的行列式、曲率和差分收敛](bbh-causal-profile/curvature.png)

在本目录执行以下命令可逐文件校验。校验通过只说明文件与归档一致，未定光线仍不能归为捕获。

~~~sh
python -c "import hashlib,json,pathlib,sys; p=pathlib.Path; m=json.loads(p('manifest.json').read_text()); bad=[k for k,v in m.items() if hashlib.sha256(p(k).read_bytes()).hexdigest()!=v]; print(len(m), 'files checked, mismatches', bad); sys.exit(bool(bad))"
~~~
