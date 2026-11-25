import test from 'node:test';
import assert from 'node:assert/strict';
import { buildTimeline, segmentAt, clock, gapLabel } from './timeline.js';

const component = (id, times) => ({ id, cameras: times.map((time) => ({ time })) });

test('splits a component at source gaps over 2 s', () => {
  const timeline = buildTimeline([component('a', [0, 0.5, 1, 5, 5.5])]);
  assert.deepEqual(timeline.segments.map((s) => [s.first, s.last]), [[0, 2], [3, 4]]);
  assert.equal(timeline.gaps.length, 1);
  assert.deepEqual(timeline.gaps[0], { start: 1, end: 5, kind: 'internal', after: 0, before: 1 });
  assert.equal(timeline.duration, 5.5);
});

test('orders components by recording time and marks unconnected gaps', () => {
  const timeline = buildTimeline([component('b', [10, 11, 12]), component('a', [0, 1, 2, 3])]);
  assert.deepEqual(timeline.segments.map((s) => s.componentId), ['a', 'b']);
  assert.deepEqual(timeline.gaps, [{ start: 3, end: 10, kind: 'unconnected', after: 0, before: 1 }]);
});

test('overlapping components never repeat a segment', () => {
  const timeline = buildTimeline([component('a', [0, 1, 2, 3, 4, 5]), component('b', [4, 5, 6, 7, 8])]);
  assert.deepEqual(timeline.segments.map((s) => s.componentId), ['a', 'b']);
  assert.deepEqual(timeline.gaps, []);
});

test('a segment inside a longer one never creates a phantom gap', () => {
  const timeline = buildTimeline([component('a', [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]),
    component('b', [5, 6, 7]), component('c', [9, 10]), component('d', [25, 26])]);
  assert.deepEqual(timeline.gaps, [{ start: 20, end: 25, kind: 'unconnected', after: 2, before: 3 }]);
});

test('ignores components with fewer than 2 cameras', () => {
  const timeline = buildTimeline([component('one', [3]), component('none', []), component('a', [0, 1])]);
  assert.deepEqual(timeline.segments.map((s) => s.componentId), ['a']);
});

test('single gapless component', () => {
  const timeline = buildTimeline([component('a', [0, 0.5, 1, 1.5])]);
  assert.equal(timeline.segments.length, 1);
  assert.deepEqual(timeline.gaps, []);
});

test('empty input has zero duration', () => {
  assert.deepEqual(buildTimeline([]), { duration: 0, segments: [], gaps: [] });
});

test('segmentAt picks the containing or next segment', () => {
  const timeline = buildTimeline([component('a', [0, 1, 2]), component('b', [4, 5])]);
  assert.equal(segmentAt(timeline, 1.5), 0);
  assert.equal(segmentAt(timeline, 3), 1);
  assert.equal(segmentAt(timeline, 4), 1);
  assert.equal(segmentAt(timeline, 99), 1);
});

test('clock formats minutes and seconds', () => {
  assert.equal(clock(0), '0:00');
  assert.equal(clock(110.3), '1:50');
  assert.equal(clock(246), '4:06');
  assert.equal(clock(2.99), '0:03');
});

test('gapLabel names the gap kind and collapses sub-second gaps', () => {
  assert.equal(gapLabel({ start: 38.9, end: 47.3, kind: 'unconnected' }), 'Jeda 0:39–0:47 · tidak tersambung');
  assert.equal(gapLabel({ start: 149, end: 157, kind: 'internal' }), 'Jeda sumber 2:29–2:37 · lintasan tidak diinterpolasi');
  assert.equal(gapLabel({ start: 164.4, end: 164.6, kind: 'unconnected' }), 'Pindah komponen di 2:44 · tidak tersambung');
});
