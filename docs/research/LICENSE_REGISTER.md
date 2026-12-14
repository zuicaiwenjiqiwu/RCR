# 许可证与出处清单

本次只保存原创研读说明、书目、公式的自述和源码索引；没有导入第三方实现、上游资源、数据或论文全文。项目文件、外部源码、软件文档、论文、天空贴图和星表数据按各自许可处理，不能用代码许可替代资产许可。

| 项目 | 审阅版本 | 可核验证据 | 采用边界 |
|---|---|---|---|
| GYOTO | 6ae21dad7748662f46cb694698405b9358b1b993 | [COPYING](https://github.com/gyoto/Gyoto/blob/6ae21dad7748662f46cb694698405b9358b1b993/COPYING) GPL v3 文本；[Scenery.C 文件头](https://github.com/gyoto/Gyoto/blob/6ae21dad7748662f46cb694698405b9358b1b993/lib/Scenery.C#L1-L16) 写 3 or later | 参考接口与论文；不直接链接、复制或分发代码。若变为依赖需另审。 |
| RAPTOR | 08cb9a2bba526dc7f0ee91e59ff7e178d0e709a1 | [LICENSE.txt](https://github.com/tbronzwaer/raptor/blob/08cb9a2bba526dc7f0ee91e59ff7e178d0e709a1/LICENSE.txt) GPL v3 文本；[main.c 文件头](https://github.com/tbronzwaer/raptor/blob/08cb9a2bba526dc7f0ee91e59ff7e178d0e709a1/main.c#L1-L30) 写 2 or later，并要求科研引用原论文 | 文件头与仓库文件分开记。参考论文和设计；复制、链接或分发前必须厘清许可及引用。 |
| 附图 Gargantua | 不适用：同名候选未选定 | 见 [开放源码报告](OPEN_SOURCE_REVIEW.md) | 不移植，不将第三方实现署给 DNEG。 |

论文引文用作者、题名、DOI/arXiv 与公式或章节位置；仓库引用用作者/项目、SHA、路径和行号。对 Gaia、Hipparcos、Tycho-2，未来若打包固定子集，另记数据发布号、查询、条款、署名、历元、波段和派生流程；当前不分发星表。

- **Eric Bruneton / black_hole_shader** · `e72b3f293409893a6fa25528b29572c96fc57f57` · [BSD-3-Clause 原文](https://github.com/ebruneton/black_hole_shader/blob/e72b3f293409893a6fa25528b29572c96fc57f57/LICENSE)。引用 R04 与固定版本。若再分发源码，保留版权、条件及免责；二进制在文档等材料重现；不得借作者背书。星表、贴图和子模块另查。
- **Gaia Sky / langurmonkey** · `c7fbca9fe4aaa927f508d36939cddd63a4e8d054` · [MPL-2.0 原文](https://github.com/langurmonkey/gaiasky/blob/c7fbca9fe4aaa927f508d36939cddd63a4e8d054/LICENSE.md)。引用 R05 与固定版本。若分发受覆盖文件及其修改，按 MPL 保留声明、提供对应源文件及获取方式。引擎许可不授予 Gaia、Hipparcos、Tycho 数据再分发权；导入前逐项核对数据引用与致谢。

### mmp/pbrt-v4

- 核对版本：[20e41fd83789f12550e2c31b2047898c9e20e46c](https://github.com/mmp/pbrt-v4/commit/20e41fd83789f12550e2c31b2047898c9e20e46c)，[LICENSE.txt](https://github.com/mmp/pbrt-v4/blob/20e41fd83789f12550e2c31b2047898c9e20e46c/LICENSE.txt) 为 Apache-2.0；[第三方清单](https://github.com/mmp/pbrt-v4/blob/20e41fd83789f12550e2c31b2047898c9e20e46c/THIRD_PARTY.md) 单独核对。
- 本轮只做源码分析与引用。未来若分发包含该代码的衍生物，附许可证，保留适用的版权、归属和其他声明，标示所改文件，按第 4 条处理适用的 NOTICE。书籍、论文、图片和场景不因代码许可而自动取得同一授权。引用 Pharr、Jakob、Humphreys，《Physically Based Rendering》第四版及对应提交、文件和行号。
