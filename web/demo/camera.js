// Recorded-camera pose at a source-video time. Gaps (no camera for over 2 s, the tour's rule)
// hold the last pose instead of inventing motion through unreconstructed footage.
import { buildTimeline } from '../tour/timeline.js';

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
  const { gaps } = buildTimeline([{ id: 'main', cameras: cameras.map((c) => ({ time: c.t })) }]);
  const gap = gaps.find((g) => t > g.start && t < g.end);
  const i = cameras.findIndex((c, k) => c.t <= t && t < cameras[k + 1].t);
  if (gap) return pose(cameras[i], { start: gap.start, end: gap.end });
  const a = cameras[i], b = cameras[i + 1], u = (t - a.t) / (b.t - a.t);
  return {
    position: a.position.map((v, k) => v + (b.position[k] - v) * u),
    quaternion: slerp(a.quaternion, b.quaternion, u),
    fov: a.fov + (b.fov - a.fov) * u,
    gap: null,
  };
}
