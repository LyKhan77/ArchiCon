// Recorded-camera pose at a source-video time. Gaps (no camera for over 2 s, the tour's rule)
// hold the last pose instead of inventing motion through unreconstructed footage.
const GAP_SECONDS = 2;  // web/tour/timeline.js buildTimeline default

function slerp(a, b, u) {
  let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  const target = dot < 0 ? b.map((v) => -v) : b;
  dot = Math.abs(dot);
  if (dot > 0.9995) {
    const q = a.map((v, i) => v + (target[i] - v) * u);
    const n = Math.hypot(...q);
    return q.map((v) => v / n);
  }
  const theta = Math.acos(dot), sin = Math.sin(theta);
  const wa = Math.sin((1 - u) * theta) / sin, wb = Math.sin(u * theta) / sin;
  return a.map((v, i) => v * wa + target[i] * wb);
}

const pose = (c, gap = null) => ({ position: [...c.position], quaternion: [...c.quaternion], fov: c.fov, gap });

export function poseAt(cameras, t) {
  const first = cameras[0], last = cameras.at(-1);
  if (t <= first.t) return pose(first);
  if (t >= last.t) return pose(last);
  const i = cameras.findIndex((c, k) => c.t <= t && t < cameras[k + 1].t);
  const a = cameras[i], b = cameras[i + 1];
  // Same threshold as the tour timeline, decided on the bracketing pair so lone edge cameras count too.
  if (b.t - a.t > GAP_SECONDS) return pose(a, { start: a.t, end: b.t });
  const u = (t - a.t) / (b.t - a.t);
  return {
    position: a.position.map((v, k) => v + (b.position[k] - v) * u),
    quaternion: slerp(a.quaternion, b.quaternion, u),
    fov: a.fov + (b.fov - a.fov) * u,
    gap: null,
  };
}
