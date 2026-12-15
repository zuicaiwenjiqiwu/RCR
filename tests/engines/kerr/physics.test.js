import test from 'node:test'
import assert from 'node:assert/strict'
import { observer, geodesic, metric, horizon, traceRay, invariants } from '../../../engines/kerr/src/physics/physics.js'

const near = (x, y, tol = 1e-10) => assert.ok(Math.abs(x - y) <= tol, `${x} differs from ${y}`)

function checkFrame({ a, X, F }) {
  const g = metric(a, X)
  for (const [i, u] of F.entries()) for (const [j, v] of F.entries()) {
    const inner = u.reduce((sum, x, m) => sum + x * v.reduce((s, y, n) => s + g[m][n] * y, 0), 0)
    near(inner, i === j ? (i ? 1 : -1) : 0)
  }
}

test('ingoing metric and stationary observers', () => {
  assert.deepEqual(metric(0, [0, 2, Math.PI / 2, 0]), [
    [0, 1, 0, -0], [1, 2, 0, -0], [0, 0, 4, 0], [-0, -0, 0, 4],
  ])
  near(horizon(.8), 1.6)
  const event = observer(-.8, 3, .7, .2, [0, 0, 0], true)
  checkFrame(event)
  near(event.F[0][3], 0)
})

test('Schwarzschild circular solution at irregular proper times, unwrapped azimuth', () => {
  const r = 8, uT = 1 / Math.sqrt(1 - 3 / r)
  const event = observer(0, r, Math.PI / 2, 2, [0, 0, 1 / Math.sqrt(r - 2)])
  event.X[0] = 10
  const times = [0, 0.017, 7.5, 7.5, 190]
  const samples = geodesic(event, times)
  assert.equal(samples.length, times.length)
  samples.forEach(({ X, F }, i) => {
    near(X[0], 10 + times[i] * uT)
    near(X[1], r)
    near(X[3], 2 + times[i] * uT / r ** 1.5)
    near(F[0][0], uT)
  })
})

test('Kerr equatorial circular orbits match both analytic angular velocities', () => {
  const a = .9, r = 10
  for (const s of [-1, 1]) {
    const omega = s / (r ** 1.5 + s * a)
    const uT = 1 / Math.sqrt(1 - 2/r + 4*a*omega/r -
      (r*r + a*a + 2*a*a/r)*omega*omega)
    const {F} = observer(a, r)
    const v = (omega*F[0][0] - F[0][3]) / F[3][3]
    const event = observer(a, r, Math.PI/2, 0, [0, 0, v])
    const period = 2*Math.PI / Math.abs(omega*uT)
    const [p] = geodesic(event, [period])
    near(p.X[1], r)
    near(p.X[0], period*uT)
    near(p.X[3], s*2*Math.PI)
  }
})

test('radial fall from rest at infinity obeys dr/dtau = -sqrt(2/r)', () => {
  const e = observer(0, 8, 1, 0, [-.5, 0, 0])
  const [p] = geodesic(e, [8])
  near(p.X[1], (8 ** 1.5 - 12 * Math.SQRT2) ** (2 / 3), 1e-9)
  near(p.F[0][1], -Math.sqrt(2 / p.X[1]), 1e-9)
  assert.throws(() => geodesic(e, [10]), /视界/)
})

test('Kerr inclined orbit conserves E, L, Q with orthonormal boosted frames', () => {
  const e = observer(.8, 9, 1, .15, [.1, .15, .35])
  const initial = invariants(e, e.F[0])
  for (const p of geodesic(e, [0, .03, 1, 25, 80])) {
    checkFrame(p)
    const constants = invariants(p, p.F[0])
    for (const key of ['E', 'L', 'Q']) near(constants[key], initial[key], 1e-9)
  }
})

test('past radial null rays hit the requested boundaries', () => {
  const e = observer(0, 8)
  const out = traceRay(e, [1, 0, 0], { source: 25 })
  const into = traceRay(e, [-1, 0, 0], { cut: .001 })
  assert.equal(out.status, '到达源球')
  assert.equal(into.status, '回溯至过去边界')
  near(out.points.at(-1).r, 25)
  near(out.points.at(-1).T, -17, 1e-5)
  near(into.points.at(-1).r, 2.001)
  assert.ok(into.error < 1e-10 && out.error < 1e-10)
  assert.ok(into.points.every((p, i, arr) => !i || p.T < arr[i - 1].T))
})

test('invalid local data and axis crossings fail explicitly', () => {
  const e = observer(0, 8, .01, 0, [0, -.5, 0])
  assert.throws(() => observer(0, 2), /视界/)
  assert.throws(() => observer(.8, 1.9, Math.PI / 2, 0, [0, 0, 0], true), /静止/)
  assert.throws(() => observer(0, 3, 0), /极轴/)
  assert.throws(() => geodesic(e, [.5]), /极轴/)
  assert.throws(() => traceRay(e, [0, 0, 0]), RangeError)
  for (const times of [[-1], [NaN], [.1, .09]]) assert.throws(() => geodesic(e, times), RangeError)
})
