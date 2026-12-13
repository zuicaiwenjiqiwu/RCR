// Local components are ordered (r, theta, psi). Right x up = +r = -forward.
// Quaternion components are (x, y, z, w), with the scalar last.
function checkVector(v, n, name) {
  if (!(Array.isArray(v) || ArrayBuffer.isView(v)) || v.length !== n)
    throw new TypeError(`${name} must have ${n} components`);
  for (let i = 0; i < n; i++)
    if (!Number.isFinite(v[i])) throw new TypeError(`${name} must be finite`);
}

function unitQuaternion(q, name) {
  checkVector(q, 4, name);
  const norm = Math.hypot(...q);
  if (Math.abs(norm - 1) > 1e-6)
    throw new RangeError(`${name} must be a unit quaternion`);
  return Array.from(q, v => v / norm);
}

export function validateCamera(camera) {
  for (const key of ['width', 'height'])
    if (!Number.isSafeInteger(camera[key]) || camera[key] <= 0)
      throw new RangeError(`${key} must be a positive integer`);
  const { fovYDeg, orientation, exposureEV, shutterFraction } = camera;
  if (!Number.isFinite(fovYDeg) || fovYDeg <= 0 || fovYDeg >= 180)
    throw new RangeError('fovYDeg must be in (0, 180)');
  unitQuaternion(orientation, 'orientation');
  if (!Number.isFinite(exposureEV)) throw new TypeError('exposureEV must be finite');
  if (!Number.isFinite(shutterFraction) || shutterFraction < 0 || shutterFraction > 1)
    throw new RangeError('shutterFraction must be in [0, 1]');
}

// q v q^-1 using two cross products. Dividing by |q|² removes roundoff
// from nearly unit orientations without mutating a shared frame.
function rotate([a, b, c, w], x, y, z, inverse = false) {
  const k = 2 / (a*a + b*b + c*c + w*w);
  const u = k * (b*z - c*y);
  const v = k * (c*x - a*z);
  const s = k * (a*y - b*x);
  const t = inverse ? -w : w;
  return [x + t*u + (b*s - c*v), y + t*v + (c*u - a*s), z + t*s + (a*v - b*u)];
}

// Validate once per camera before tracing. Integer coordinates denote pixel
// centers, with (0, 0) at the top left. Fractional samples are allowed.
export function pixelDirection(camera, x, y) {
  const { width, height, fovYDeg, orientation } = camera;
  const scale = 2 * Math.tan(fovYDeg * Math.PI / 360) / height;
  const right = (x - (width - 1) / 2) * scale;
  const down = (y - (height - 1) / 2) * scale;
  const k = 1 / Math.hypot(1, down, right);
  return rotate(orientation, -k, down*k, right*k);
}

// Past tangent in coordinate components. F stores tetrad vectors as rows.
export function pixelRay({ camera, F }, x, y) {
  const [r, theta, psi] = pixelDirection(camera, x, y);
  const ray = new Array(4);
  for (let i = 0; i < 4; i++)
    ray[i] = -F[0][i] + r*F[1][i] + theta*F[2][i] + psi*F[3][i];
  return ray;
}

// Return continuous [x, y], including points outside the sensor. Directions
// on or behind the camera plane have no finite forward projection.
export function projectDirection(camera, dir) {
  checkVector(dir, 3, 'dir');
  const { width, height, fovYDeg, orientation } = camera;
  const [r, down, right] = rotate(orientation, dir[0], dir[1], dir[2], true);
  if (r >= 0) return null;
  const f = height / (2 * Math.tan(fovYDeg * Math.PI / 360));
  return [(width - 1) / 2 - f*(right/r), (height - 1) / 2 - f*(down/r)];
}

export function slerp(q0, q1, t) {
  if (!Number.isFinite(t)) throw new TypeError('t must be finite');
  const a = unitQuaternion(q0, 'q0');
  const b = unitQuaternion(q1, 'q1');
  let dot = a.reduce((sum, x, i) => sum + x*b[i], 0);
  if (dot < 0) {
    dot = -dot;
    for (let i = 0; i < 4; i++) b[i] = -b[i];
  }
  let u = 1 - t, v = t;
  if (dot < 1 - 1e-8) {
    const angle = Math.acos(dot);
    const denominator = Math.sin(angle);
    u = Math.sin(u * angle) / denominator;
    v = Math.sin(v * angle) / denominator;
  }
  const q = a.map((x, i) => u*x + v*b[i]);
  const norm = Math.hypot(...q);
  return q.map(x => x / norm);
}
