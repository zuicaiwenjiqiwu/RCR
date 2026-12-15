// Ingoing Kerr–Schild (T,r,theta,psi), G=M=c=1, signature -+++.
// F is a row tetrad. Spatial components refer to (outward, south, azimuth).
import {
  metric, horizon, observer as localFrame, invariants, dot, mv,
  boost, launch, trace, rhs, rk, defect,
} from '../../vendor/kerr.js'

export { metric, horizon, invariants }

function vector(x, n) {
  return (Array.isArray(x) || ArrayBuffer.isView(x)) && x.length === n &&
    Array.from(x).every(Number.isFinite)
}

function exterior(a, r, theta) {
  if (!Number.isFinite(a) || Math.abs(a) > 0.998)
    throw new RangeError('自旋参数要求 |a| ≤ 0.998')
  if (!Number.isFinite(r) || !(r > horizon(a) + 1e-8))
    throw new RangeError('ZAMO 标架要求在外视界之外')
  if (!(theta > 1e-8 && theta < Math.PI - 1e-8))
    throw new RangeError('ZAMO 标架在极轴处无定义')
}

export function observer(a, r, theta = Math.PI / 2, psi = 0, v = [0, 0, 0], stationary = false) {
  exterior(a, r, theta)
  if (!Number.isFinite(psi) || !vector(v, 3) || dot(v, v) >= 1)
    throw new RangeError('方位角须为有限值，局域三速度的模须小于 1')
  if (stationary && r <= horizon(a * Math.cos(theta)))
    throw new RangeError('静止观测者须在静止极限面之外')
  return localFrame(a, r, theta, psi, Array.from(v), stationary)
}

function checkEvent({ a, X, F }) {
  if (!vector(X, 4) || !Array.isArray(F) || F.length !== 4 || !Array.from(F).every(row => vector(row, 4)))
    throw new RangeError('事件需提供有限四坐标和四维正交标架')
  exterior(a, X[1], X[2])
  if (F[0][0] <= 0) throw new RangeError('四速度须指向未来')
  const g = metric(a, X)
  for (let i = 0; i < 4; i++) {
    const p = mv(g, F[i])
    for (let j = 0; j <= i; j++) {
      const expected = i === j ? (i === 0 ? -1 : 1) : 0
      if (!(Math.abs(dot(p, F[j]) - expected) < 1e-6))
        throw new RangeError('标架须正交归一')
    }
  }
}

// direction points from the observer toward the apparent source.
// tau in a ray point denotes affine parameter with k·U = +1 at launch.
export function traceRay({ a, X, F }, direction, options = {}) {
  checkEvent({ a, X, F })
  if (!vector(direction, 3) || Math.abs(dot(direction, direction) - 1) > 1e-7)
    throw new RangeError('光线方向须为单位三向量')
  for (const key of ['step', 'limit', 'source', 'cut', 'maxTime']) {
    const x = options[key]
    if (x !== undefined && !(Number.isFinite(x) && x > 0))
      throw new RangeError(key + ' 必须为有限正数')
  }
  if (options.limit !== undefined && !Number.isInteger(options.limit))
    throw new RangeError('limit 必须为整数')
  const length = Math.hypot(...direction)
  const ray = trace(launch({ a, X, F }, [-1, ...Array.from(direction, x => x / length)]), options)
  for (const p of ray.points) p.X = [p.T, p.r, p.theta, p.phi]
  return ray
}

// The laboratory equations use Mino time lambda. Divide each derivative
// by d(tau)/d(lambda) = Sigma so every requested endpoint is an RK endpoint.
function properRhs(c, y, d) {
  rhs(c, y, d)
  const sigma = d[9]
  for (let i = 0; i < d.length; ++i) d[i] /= sigma
}

function sample(c, y, psi) {
  const r = 1 / y[0], b = Math.hypot(y[2], y[4])
  const theta = Math.atan2(b, y[3])
  const { a, L } = c
  const { X, F } = observer(a, r, theta, psi)
  X[0] = y[10]
  const g = metric(a, X), sigma = g[2][2]
  // Project the tangent onto the ZAMO triad. Using gamma*v avoids
  // subtracting nearly equal coordinate time and radial components.
  const q = [
    -r * r * y[1] / (sigma * F[1][1]),
    (y[3] * (y[2] * y[5] + y[4] * y[7]) / b - b * y[6]) / Math.sqrt(sigma),
    L / Math.sqrt(g[3][3]),
  ]
  const gamma = Math.hypot(1, ...q)
  return { a, X, F: boost(F, q.map(x => x / gamma)) }
}

// Axes are redefined by a rotation-free boost at each event, not transported.
export function geodesic({ a, X, F }, times) {
  checkEvent({ a, X, F })
  const c = launch({ a, X, F }, [1, 0, 0, 0], 1)
  const y = Float64Array.from(c.initial), advance = rk(11, properRhs)
  const full = y.slice(), half = y.slice(), end = y.slice()
  let tau = 0, longitude = 0, steps = 0
  return Array.from(times, target => {
    if (!Number.isFinite(target) || target < tau)
      throw new RangeError('固有时须为非负、单调不减的有限数')
    while (tau < target) {
      const r = 1 / y[0]
      const h = Math.min(target - tau, 0.02 * r * Math.min(
        Math.sqrt(r), r / c.scale, 1 / Math.max(1e-12, Math.abs(y[1])),
      ))
      if (++steps > 1e6 || tau + h === tau)
        throw new RangeError('测地线积分超过步数或浮点精度上限')
      advance(c, y, h, full)
      advance(c, y, h / 2, half)
      advance(c, half, h / 2, end)
      // Step doubling cancels the leading local RK4 truncation error.
      for (let i = 0; i < y.length; ++i) end[i] += (end[i] - full[i]) / 15
      exterior(a, 1 / end[0], Math.atan2(Math.hypot(end[2], end[4]), end[3]))
      if (!end.every(Number.isFinite) || defect(c, end) > 1e-7)
        throw new RangeError('测地线积分误差过大')
      const cos = y[2] * end[2] + y[4] * end[4]
      if (cos < 0 && Math.abs(c.L) < 1e-12)
        throw new RangeError('测地线穿过极轴，方位角失去定义')
      longitude += Math.atan2(y[4] * end[2] - y[2] * end[4], cos)
      y.set(end)
      tau = h === target - tau ? target : tau + h
    }
    return sample(c, y, y[8] + longitude)
  })
}
