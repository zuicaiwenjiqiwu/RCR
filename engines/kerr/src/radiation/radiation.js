// Past-directed k, k·U_obs = 1. Only circular/static emitters have
// U_em = uT (∂T + omega ∂psi). E = -k_T, L = k_psi.
function positive(x) {
  if (!Number.isFinite(x) || x <= 0) throw new RangeError('频率、频移因子和 uT 须为有限正数')
  return x
}

export function redshift(E, L, uT, omega = 0) {
  if (!Number.isFinite(E) || !Number.isFinite(L) || !Number.isFinite(omega))
    throw new RangeError('E、L、omega 须为有限数')
  return positive(1 / (positive(uT) * (-E + omega * L)))
}

function intensity(I) {
  if (!Number.isFinite(I) || I < 0) throw new RangeError('辐射强度须为有限非负数')
  return I
}

// Vacuum transport conserves I_nu / nu^3. Integrating over dnu_obs
// introduces one additional g. https://academic.oup.com/mnras/article/464/4/4567/2562611
export function shiftSpectrum(fn, nu, g) {
  const emitted = positive(positive(nu) / positive(g))
  return intensity(g ** 3 * intensity(fn(emitted)))
}

export function bolometric(I, g) {
  return intensity(intensity(I) * positive(g) ** 4)
}

// Wyman, Sloan & Shirley (2013), Eq. 4, CIE 1931 2° observer, wavelength in nm.
// https://jcgt.org/published/0002/02/01/
const samples = Array.from({ length: 200 }, (_, i) => {
  const nm = 381 + 2 * i
  function lobe(center, left, right) {
    const t = (nm - center) * (nm < center ? left : right)
    return Math.exp(-0.5 * t * t)
  }
  const x = 0.362 * lobe(442, 0.0624, 0.0374) + 1.056 * lobe(599.8, 0.0264, 0.0323)
    - 0.065 * lobe(501.1, 0.049, 0.0382)
  const y = 0.821 * lobe(568.8, 0.0213, 0.0247) + 0.286 * lobe(530.9, 0.0613, 0.0322)
  const z = 1.217 * lobe(437, 0.0845, 0.0278) + 0.681 * lobe(459, 0.0385, 0.0725)
  // Planck B_lambda. Common factors including the 2 nm bin width cancel.
  const weight = (550 / nm) ** 5
  const hcOverK = 6.62607015e-34 * 299792458 / 1.380649e-23 * 1e9
  // Gaussian tails drift toward green at very low T. Approximate the
  // nearly constant far-red chromaticity and half-value width (~10 nm)
  // from https://cie.co.at/datatable/cie-1931-colour-matching-functions-2-degree-observer
  if (nm > 670) {
    const tail = weight * 2 ** ((670 - nm) / 10)
    return [hcOverK / nm, 0.0874 * tail, 0.032 * tail, 0]
  }
  return [hcOverK / nm, weight * x, weight * y, weight * z]
})

function integrate(T) {
  let X = 0, Y = 0, Z = 0
  for (const [a, x, y, z] of samples) {
    const f = 1 / Math.expm1(a / T)
    X += f * x
    Y += f * y
    Z += f * z
  }
  return [X, Y, Z]
}

const referenceY = integrate(6500)[1]
function linearRGB(T) {
  const [X, Y, Z] = integrate(T)
  // XYZ to linear sRGB (D65). Keep highlights, clip out-of-gamut negatives.
  return [
    3.24097 * X - 1.537383 * Y - 0.498611 * Z,
    -0.969244 * X + 1.875968 * Y + 0.041555 * Z,
    0.05563 * X - 0.203977 * Y + 1.056972 * Z,
  ].map(v => Math.max(0, v / referenceY))
}

// g^3 B_nu(nu/g, T) = B_nu(nu, gT). Pass the observed temperature gT.
// Lazy logarithmic grid anchored at 6500 K. Interpolate in log radiance
// through the steep Wien tail, linearly when a channel crosses zero.
const table = new Map()
function sample(i) {
  if (!table.has(i)) table.set(i, linearRGB(6500 * 2 ** (i / 256)))
  return table.get(i)
}

export function blackbodyRGB(T) {
  if (!Number.isFinite(T) || T < 0) throw new RangeError('色温须为有限非负数')
  if (T < 100 || T > 1e6) return T === 0 ? [0, 0, 0] : linearRGB(T)
  const p = 256 * Math.log2(T / 6500)
  const i = Math.floor(p), t = p - i
  const a = sample(i), b = sample(i + 1)
  return a.map((v, j) => v && b[j]
    ? v * (b[j] / v) ** t
    : v + (b[j] - v) * t)
}

// Per-channel Reinhard compression followed by the sRGB transfer function.
export function displayRGB(rgb, exposureEV = 0) {
  if (rgb?.length !== 3 || !Number.isFinite(exposureEV))
    throw new RangeError('需要三个 RGB 分量和有限曝光补偿')
  const gain = 2 ** exposureEV
  return Array.from(rgb, v => {
    if (!Number.isFinite(v)) throw new RangeError('RGB 分量须为有限数')
    if (v <= 0) return 0
    const x = 1 / (1 + 1 / (gain * v))
    const s = x <= 0.0031308 ? 12.92 * x : 1.055 * x ** (1 / 2.4) - 0.055
    return Math.round(255 * s)
  })
}
