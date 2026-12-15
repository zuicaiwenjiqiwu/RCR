# 独立引擎示例

将本目录复制到 engines/oscillator 后，平台自动发现该引擎。仅需 Python 标准库。独立测试在临时工作区复制模板，不修改真实注册表。

```sh
python -m rcr run oscillator simulate --config engines/oscillator/examples/period.json
python -m unittest tests.integration.test_extension
```

单位质量、单位振幅，$\ddot x+\omega^2x=0$，$x(0)=1$，$v(0)=0$。对一个周期等相位采样，steps 为正整数，omega 为正角频率。states.csv 保存 t、x、v 及 $E=(v^2+\omega^2x^2)/2$。验证周期末状态与能量守恒。

新增自己的引擎时改目录、清单 ID、任务与模块名，将物理方程放入 physics，补充依赖和示例。在 tests/engines 下添加同名测试包，研究配置放 experiments。参考[协议](../../docs/architecture/README.md)。
