// Adapted from ../General Relativity Laboratory/kerr.js (SHA256 03CADC22D3C3E9DB6EAD31490147A91172E31E834F8258D225548E57E2B8BB9F).
// Removed unrelated exports. RK4 accepts an optional derivative for proper-time steps.
// Coordinate order (T,r,theta,psi); signature -+++, M=1. Y is north.
export const sq = (x) => x * x,
  PI = Math.PI,
  degree = PI / 180
export const horizon = (a) => 1 + Math.sqrt(1 - a * a)
export const dot = (x, y) => x.reduce((v, w, i) => v + w * y[i], 0)
export const mv = (g, x) => g.map((row) => dot(row, x))
export const mix4 = (F, v) =>
  F[0].map((_, i) => v.reduce((sum, k, j) => sum + k * F[j][i], 0))
export function metric(a, [T, r, th]) {
  const b = sq(Math.sin(th)),
    S = r * r + a * a * (1 - b),
    H = (2 * r) / S,
    w = -a * b
  return [
    [H - 1, H, 0, H * w],
    [H, 1 + H, 0, (1 + H) * w],
    [0, 0, S, 0],
    [H * w, (1 + H) * w, 0, (r * r + a * a) * b + H * w * w],
  ]
}
export function boost(F, v) {
  const b = dot(v, v)
  if (!(b < 1)) throw Error('局域速度必须小于 c')
  const G = 1 / Math.sqrt(1 - b),
    h = (G * G) / (1 + G)
  return [
    mix4(F, [G, ...v.map((x) => G * x)]),
    ...v.map((x, i) =>
      mix4(F, [G * x, ...v.map((y, j) => Number(i === j) + h * x * y)]),
    ),
  ]
}
export function observer(
  a,
  r,
  theta = PI / 2,
  psi = 0,
  v = [0, 0, 0],
  stationary = false,
) {
  if (!(r > horizon(a) && Math.abs(a) <= 0.998 && theta > 0 && theta < PI))
    throw Error('ZAMO 初值要求视界外且避开极轴')
  const X = [0, r, theta, psi],
    g = metric(a, X),
    D = r * r - 2 * r + a * a,
    S = g[2][2],
    A = sq(r * r + a * a) - a * a * D * sq(Math.sin(theta)),
    alpha = Math.sqrt((S * D) / A),
    omega = (2 * a * r) / A
  const er = Math.sqrt(D / S),
    B = Math.sqrt(g[3][3])
  let F = [
    [1 / alpha, 0, 0, omega / alpha],
    [(2 * r * er) / D, er, 0, (a * er) / D],
    [0, 0, 1 / Math.sqrt(S), 0],
    [0, 0, 0, 1 / B],
  ]
  if (stationary) F = boost(F, [0, 0, (-omega * B) / alpha])
  return { a, X, F: boost(F, v) }
}
export function invariants({ a, X }, U, k = 1) {
  const [, r, th] = X,
    p = mv(metric(a, X), U),
    E = -p[0],
    L = p[3],
    Q =
      p[2] ** 2 +
      sq(Math.cos(th)) * (a * a * (k - E * E) + sq(L / Math.sin(th)))
  return { E, L, Q, K: Q + sq(L - a * E) }
}
// Linear local-to-Carter seed map. Rows E, L, du/dlambda, dtheta/dlambda.
export function seedRows({ a, X, F }) {
  const [, r, th] = X,
    g = metric(a, X),
    S = g[2][2]
  return [
    F.map((w) => -dot(g[0], w)),
    F.map((w) => dot(g[3], w)),
    F.map((w) => (-S * w[1]) / r ** 2),
    F.map((w) => S * w[2]),
  ]
}
export function launch(event, local, k = 0) {
  const { a, X } = event,
    [T, r, th, psi] = X
  const [E, L, p, B] = (event.rows || seedRows(event)).map((row) =>
    dot(row, local),
  )
  const c = Math.cos(th),
    b = Math.sin(th),
    l = L / b,
    A = a * a * (E * E - k),
    Q = B * B + c * c * (l * l - A),
    K = Q + sq(L - a * E)
  // Intermediate sphere n=(0,c,b) at launch; final longitude includes psi and chi.
  return {
    a,
    E,
    L,
    Q,
    K,
    A,
    k,
    past: local[0] < 0,
    initial: [1 / r, p, 0, c, b, l, -b * B, c * B, psi, 0, T],
    scale: Math.max(1, Math.sqrt(Math.max(0, K)) + Math.abs(a * E)),
  }
}
export function radial(c, u) {
  const { a, E, L, K, k } = c
  return (
    sq(E + a * (a * E - L) * u * u) -
    (1 - 2 * u + a * a * u * u) * (k + K * u * u)
  )
}
export function rhs(c, y, d) {
  const { a, E, L, Q, K, A, k } = c,
    u = y[0],
    p = y[1],
    z = y[3],
    u2 = u * u
  const P = E + a * (a * E - L) * u2,
    D = 1 - 2 * u + a * a * u2
  const H = P * p > 0 ? (k + K * u2) / (P + p) : (P - p) / D
  d[0] = p
  d[1] = k + (A - L * L - Q) * u + 3 * K * u2 - 2 * a * a * Q * u2 * u
  const f = -(sq(y[5]) + sq(y[6]) + sq(y[7]) + A * z * z)
  for (let i = 2; i <= 4; i++) {
    d[i] = y[i + 3]
    d[i + 3] = f * y[i]
  }
  d[6] += A * z
  d[8] = a * (H - E)
  if (d.length > 9) {
    d[9] = 1 / u2 + a * a * z * z
    d[10] = E * d[9] + (2 * H) / u
  }
}
export function rk(n, derivative = rhs) {
  const b = new Float64Array(n),
    d = new Float64Array(n),
    v = new Float64Array(n)
  return (c, y, h, out) => {
    derivative(c, y, d)
    for (let j = 0; j < n; j++) {
      v[j] = d[j]
      b[j] = y[j] + h * 0.5 * d[j]
    }
    for (let i = 0; i < 2; i++) {
      derivative(c, b, d)
      for (let j = 0; j < n; j++) {
        v[j] += 2 * d[j]
        b[j] = y[j] + h * (i ? 1 : 0.5) * d[j]
      }
    }
    derivative(c, b, d)
    for (let j = 0; j < n; j++) out[j] = y[j] + (h / 6) * (v[j] + d[j])
  }
}
export function skyDir(y) {
  const b = Math.cos(y[8]),
    s = Math.sin(y[8])
  return [y[2] * b + y[4] * s, y[3], y[4] * b - y[2] * s]
}
export function defect(c, y) {
  const [u, p, x, z, w, i, j, l] = y
  return Math.max(
    Math.abs(p * p - radial(c, u)) / (1 + p * p),
    Math.abs(x * x + z * z + w * w - 1),
    Math.abs(w * i - x * l - c.L) / (1 + Math.abs(c.L)),
    Math.abs(i * i + j * j + l * l - c.L * c.L - c.A * z * z - c.Q) /
      (1 + c.scale * c.scale),
  )
}
export function trace(
  c,
  {
    step = 0.035,
    limit = 6000,
    source = 100,
    cut = 0.0005,
    maxTime = 2000,
  } = {},
) {
  const points = [],
    advance = rk(11),
    y = Float64Array.from(c.initial),
    a = c.a
  let status = '达到步数上限',
    error = 0
  for (let m = 0; m < limit; m++) {
    const r = 1 / y[0],
      tau = y[9],
      dir = skyDir(y)
    error = Math.max(error, defect(c, y))
    points.push({
      r,
      t: tau,
      tau,
      T: y[10],
      phi: Math.atan2(dir[0], dir[2]),
      theta: Math.acos(Math.max(-1, Math.min(1, y[3]))),
      error,
      xyz: dir.map((t) => t * r),
    })
    if (!Number.isFinite(error + tau + y[10]) || error > 0.001) {
      status = '精度不足'
      break
    }
    if (
      (r <= horizon(a) + cut + 1e-14 && y[1] > 0) ||
      (r < horizon(a) &&
        r > horizon(a) - cut &&
        c.E + (a * (a * c.E - c.L)) / r ** 2 > 0)
    ) {
      status = c.past ? '回溯至过去边界' : '抵达视界邻域'
      break
    }
    if (r >= source * (1 - 1e-14) && y[1] < 0) {
      status = '到达源球'
      break
    }
    if (tau >= maxTime) {
      status = '达到时间上限'
      break
    }
    let h = Math.min(step / c.scale, (0.04 * y[0]) / (Math.abs(y[1]) + 1e-14))
    if (r < horizon(a) && c.E + (a * (a * c.E - c.L)) / r ** 2 > 0 && y[1] < 0)
      h = Math.min(h, (0.15 * (y[0] - 1 / horizon(a))) / -y[1])
    if (y[1] > 0 && r > horizon(a))
      h = Math.min(h, (0.15 * (1 / horizon(a) - y[0])) / y[1])
    const trial = y.slice()
    advance(c, y, h, trial)
    const ended = (w) =>
      w[9] >= maxTime ||
      (w[0] <= 1 / source && w[1] < 0) ||
      (w[0] >= 1 / (horizon(a) + cut) && w[1] > 0 && r > horizon(a) + cut)
    if (ended(trial)) {
      let lo = 0,
        hi = h
      for (let j = 0; j < 42; j++) {
        const mid = (lo + hi) / 2
        advance(c, y, mid, trial)
        if (ended(trial)) hi = mid
        else lo = mid
      }
      advance(c, y, hi, trial)
    }
    y.set(trial)
  }
  return { ...c, points, error, status }
}

