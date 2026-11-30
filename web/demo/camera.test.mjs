import test from 'node:test';
import assert from 'node:assert/strict';
import { poseAt } from './camera.js';

const s = Math.SQRT1_2;
const cam = (t, x, quaternion = [0, 0, 0, 1]) => ({ t, position: [x, 0, 0], quaternion, fov: 60 });
const near = (got, want) => got.forEach((v, i) => assert.ok(Math.abs(v - want[i]) < 1e-6, `${got} vs ${want}`));

test('position is linear between neighbouring cameras', () => {
  const pose = poseAt([cam(0, 0), cam(1, 2)], 0.5);
  near(pose.position, [1, 0, 0]);
  assert.equal(pose.gap, null);
  assert.equal(pose.fov, 60);
});

test('rotation is slerp between neighbouring cameras', () => {
  const pose = poseAt([cam(0, 0), cam(1, 0, [0, s, 0, s])], 0.5);
  near(pose.quaternion, [0, Math.sin(Math.PI / 8), 0, Math.cos(Math.PI / 8)]);
});

test('inside a camera gap the pose holds the last camera before it', () => {
  const cameras = [cam(0, 0), cam(1, 1), cam(6, 9), cam(7, 10)];
  const pose = poseAt(cameras, 3.5);
  near(pose.position, [1, 0, 0]);
  assert.deepEqual(pose.gap, { start: 1, end: 6 });
});

test('times before the first and after the last camera clamp', () => {
  const cameras = [cam(2, 5), cam(3, 6)];
  near(poseAt(cameras, 0).position, [5, 0, 0]);
  near(poseAt(cameras, 9).position, [6, 0, 0]);
  assert.equal(poseAt(cameras, 9).gap, null);
});

test('a lone camera next to a long gap still marks the gap', () => {
  const first = poseAt([cam(0, 0), cam(5, 5), cam(6, 6)], 2.5);
  near(first.position, [0, 0, 0]);
  assert.deepEqual(first.gap, { start: 0, end: 5 });
  const last = poseAt([cam(0, 0), cam(1, 1), cam(6, 6)], 3.5);
  near(last.position, [1, 0, 0]);
  assert.deepEqual(last.gap, { start: 1, end: 6 });
});
