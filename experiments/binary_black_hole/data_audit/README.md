# G0 公开数据审计

在仓库根目录运行，Python 3.11+。实测 Windows、Python 3.13.5、NumPy 2.5.5、h5py 3.16.0。建议使用独立虚拟环境。NumPy 负责分块统计，h5py 读取 Carpet 输出。无随机采样。此实验不加载 RCR 引擎。

```sh
python -m pip install numpy==2.5.5 h5py==3.16.0
python experiments/binary_black_hole/data_audit/audit.py output/bbh-g0-recheck --download
python experiments/binary_black_hole/data_audit/audit.py output/bbh-g0-recheck
```

首条审计命令下载约 24 MB，已有文件不会覆盖。第二条离线复查。标准输出为 JSON，可重定向到新的结果文件。SHA-256 不匹配、服务端忽略 Range 或文件结构改变均应停止检查，保留原目录并换独立目录重试。不要为消除错误重写 [sha256.json](sha256.json)。

[audit.py](audit.py) 内 SOURCES 固定来源与闭区间。coords 和 levels 为完整 ZIP 成员，part1 是度规成员的前 65,536 个压缩文件字节（含局部头），zip_tail 为 Zenodo ZIP 末尾 8,000,000 字节。分段哈希只适用于相应字节范围。仅解析 ZIP 尾部中完整可读的 HDF5 成员。时间偏差比较按升序对应的两个时间表。度规抽样只覆盖文件开头，不能代表所有时刻。

完整核对 [Zenodo 155394](https://zenodo.org/records/155394) 的公开子集另需约 375 MB。以下命令在新的输出目录执行，Windows PowerShell 使用 curl.exe，Linux 使用 curl。

```sh
curl -fL https://zenodo.org/records/155394/files/GW150914_28.tar.xz -o output/bbh-g0-recheck/GW150914_28.tar.xz
python experiments/binary_black_hole/data_audit/inspect_et.py output/bbh-g0-recheck/GW150914_28.tar.xz
```

[inspect_et.py](inspect_et.py) 对照发布 MD5 后逐文件统计，不写出解压目录。实测 SHA-256 为 `e6bbccffcda050219816889a84494b695abf055dd3743fd0b7e29d421d4164a6`。检查 HDF5 网格属性和轨迹时限，未逐点验证所有场值。时间输出保留浮点差异。[结果、许可和阻塞原因](../../../docs/research/binary_black_hole/feasibility_report.md)。
