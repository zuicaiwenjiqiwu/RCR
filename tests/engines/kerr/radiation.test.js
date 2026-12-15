import test from 'node:test'
import assert from 'node:assert/strict'
import { redshift, shiftSpectrum, bolometric, blackbodyRGB, displayRGB } from '../../../engines/kerr/src/radiation/radiation.js'

test('Schwarzschild 静止源与有限半径观察者的引力红移', () => {
  const lapse = r => Math.sqrt(1 - 2 / r)
  const g = redshift(-lapse(40), 3, 1 / lapse(6))
  assert.ok(Math.abs(g - lapse(6) / lapse(40)) < 1e-14)
})

test('过去向切矢量的方位符号符合纵向多普勒公式', () => {
  const r = 10, v = 0.6, gamma = 1 / Math.sqrt(1 - v * v)
  for (const sign of [-1, 1]) {
    const g = redshift(-1, sign * r, gamma, v / r)
    assert.ok(Math.abs(g - Math.sqrt((1 - sign * v) / (1 + sign * v))) < 1e-14)
  }
})

test('真空传播保持普朗克谱形，频率积分给出四次方增益', () => {
  const planck = (nu, T) => nu ** 3 / Math.expm1(nu / T)
  for (const g of [0.4, 1, 2.3]) {
    const shifted = nu => shiftSpectrum(f => planck(f, 1), nu, g)
    assert.ok(Math.abs(shifted(3) / planck(3, g) - 1) < 1e-13)
    let sum = 0
    for (let i = 0; i < 12000; ++i) sum += shifted((i + 0.5) / 100) / 100
    assert.ok(Math.abs(sum / bolometric(Math.PI ** 4 / 15, g) - 1) < 1e-9)
  }
})

test('黑体亮度、色温与查表返回值独立性', () => {
  assert.deepEqual(blackbodyRGB(0), [0, 0, 0])
  let prev = 0
  for (const T of [100, 400, 1000, 2000, 3000, 6500, 10000, 100000]) {
    const [r, g, b] = blackbodyRGB(T)
    assert.ok([r, g, b].every(v => Number.isFinite(v) && v >= 0))
    const Y = 0.212639 * r + 0.715169 * g + 0.072192 * b
    assert.ok(Y > prev)
    prev = Y
    if (T <= 3000) assert.ok(r > g && g >= b)
    if (T === 6500) assert.ok(Math.abs(Y - 1) < 1e-5)
    if (T >= 10000) assert.ok(b > g && g > r && r > 1)
  }
  blackbodyRGB(6500).fill(0)
  assert.ok(blackbodyRGB(6500)[0] > 1)
})

test('线性曝光、Reinhard 压缩与 sRGB 两段编码', () => {
  assert.deepEqual(displayRGB([-1, 0.001, 1]), [0, 3, 188])
  assert.deepEqual(displayRGB([0, 0.5, 1e8], 1), [0, 188, 255])
})

test('拒绝非物理频率、强度、温度以及无效 RGB', () => {
  for (const run of [
    () => redshift(1, 0, 1), () => redshift(-1, -1, 1, 1),
    () => shiftSpectrum(() => 1, 0, 1), () => bolometric(-1, 1),
    () => bolometric(1, -1), () => blackbodyRGB(-1), () => blackbodyRGB(Infinity),
    () => displayRGB([0, NaN, 0]), () => displayRGB([0, 0, 0], Infinity),
  ]) assert.throws(run, RangeError)
})
