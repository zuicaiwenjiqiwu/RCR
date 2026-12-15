import test from 'node:test';
import assert from 'node:assert/strict';
import {
  pixelDirection, pixelRay, projectDirection, slerp, validateCamera,
} from '../../../engines/kerr/src/camera/camera.js';

const camera = {
  width: 8, height: 4, fovYDeg: 90, orientation: [0, 0, 0, 1],
  exposureEV: 0, shutterFraction: 0,
};

function close(actual, expected, tol = 1e-12) {
  assert.equal(actual.length, expected.length);
  expected.forEach((x, i) => assert.ok(Math.abs(actual[i] - x) <= tol,
    `component ${i}: ${actual[i]} vs ${x}`));
}

test('pixel centers, image handedness, vertical field and aspect ratio', () => {
  close(pixelDirection(camera, 3.5, 1.5), [-1, 0, 0]);
  close(pixelDirection(camera, 3.5, -0.5), [-Math.SQRT1_2, -Math.SQRT1_2, 0]);
  close(pixelDirection(camera, 7.5, 1.5), [-1/Math.sqrt(5), 0, 2/Math.sqrt(5)]);
  close(projectDirection(camera, [-4, -3, -7]), [0, 0]);
  close(projectDirection(camera, [-1, 3, 4]), [11.5, 7.5]);
  assert.equal(projectDirection(camera, [1, 0, 0]), null);
  assert.equal(projectDirection(camera, [0, 1, 0]), null);
});

test('active rotation around theta and inverse projection with subpixel samples', () => {
  const q = [0, Math.SQRT1_2, 0, Math.SQRT1_2];
  close(pixelDirection({ ...camera, orientation: q }, 3.5, 1.5), [0, 0, 1]);
  for (const orientation of [camera.orientation, q, [0.5, -0.5, 0.5, 0.5]]) {
    const c = { ...camera, orientation, width: 9, fovYDeg: 115 };
    for (let y = 0; y < c.height; y++) for (let x = 0; x < c.width; x++) {
      const d = pixelDirection(c, x + 0.125, y - 0.25);
      close([Math.hypot(...d)], [1]);
      close(projectDirection(c, d), [x + 0.125, y - 0.25]);
    }
  }
});

test('past null rays in a boosted tetrad with permuted spatial axes', () => {
  const F = [[1.25, 0.75, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0.75, 1.25, 0, 0]];
  const dot = (a, b) => -a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3];
  close(pixelRay({ camera, F }, 3.5, 1.5), [-1.25, -0.75, -1, 0]);
  for (const [x, y] of [[0, 0], [7, 3], [5, 2]]) {
    const k = pixelRay({ camera, F }, x, y);
    close([dot(k, k), dot(F[0], k)], [0, 1]);
    close(F.slice(1).map(e => dot(e, k)), pixelDirection(camera, x, y));
  }
});

test('slerp takes the shorter arc and handles antipodal representatives', () => {
  const a = camera.orientation;
  const b = Object.freeze([0, 0, -Math.sqrt(3)/2, -0.5]);
  close(slerp(a, b, 0.25), [0, 0, Math.sin(Math.PI/12), Math.cos(Math.PI/12)]);
  close(slerp(a, [0, 0, 0, -1], 0.5), a);
  close(slerp(a, [1e-8, 0, 0, 1], 0.5), [5e-9, 0, 0, 1]);
  assert.throws(() => slerp(a, [0, 0, 0, 0], 0.5));
});

test('camera validation rejects malformed and nonphysical inputs', () => {
  validateCamera(camera);
  validateCamera({ ...camera, shutterFraction: 1, exposureEV: -2 });
  for (const change of [
    { width: 0 }, { height: 1.5 }, { fovYDeg: 180 }, { fovYDeg: 0 },
    { fovYDeg: NaN }, { exposureEV: Infinity }, { shutterFraction: -0.1 },
    { shutterFraction: 1.1 }, { orientation: [1, 0, 0] },
    { orientation: [0, 0, 0, 2] }, { orientation: [0, 0, 0, NaN] },
  ]) assert.throws(() => validateCamera({ ...camera, ...change }));
});
