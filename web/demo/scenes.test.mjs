import test from 'node:test';
import assert from 'node:assert/strict';
import { buildScenes, sceneAt, splitTime } from './scenes.js';

const data = { fps: 30, jobs: [{ split: { start: 20, end: 45, speed: 1 } }, { split: { start: 5, end: 15, speed: 2 } }] };

test('scene order and total frames follow the scene durations', () => {
  const { total, scenes } = buildScenes(data);
  assert.deepEqual(scenes.map((s) => [s.id, s.job]), [['intro', null], ['steps', null],
    ['pipeline', 0], ['outputs', 0], ['split', 0], ['pipeline', 1], ['outputs', 1], ['split', 1], ['outro', null]]);
  const seconds = 4 + 8 + (14 + 6 + 25) + (14 + 6 + 5) + 3;
  assert.equal(total, seconds * 30);
  assert.equal(scenes.at(-1).end, total);
  scenes.slice(1).forEach((s, i) => assert.equal(s.start, scenes[i].end));
});

test('sceneAt maps the first and last frame of every scene', () => {
  const timeline = buildScenes(data);
  for (const scene of timeline.scenes) {
    assert.deepEqual(sceneAt(timeline, scene.start), { scene, local: 0 });
    assert.deepEqual(sceneAt(timeline, scene.end - 1), { scene, local: scene.end - 1 - scene.start });
  }
});

test('splitTime starts at the span start and follows speed', () => {
  const { scenes } = buildScenes(data);
  const split = scenes.filter((s) => s.id === 'split');
  assert.equal(splitTime(split[0], 0, data.jobs[0].split, 30), 20);
  assert.equal(splitTime(split[1], 30, data.jobs[1].split, 30), 7);
});
