// Frame-to-scene mapping for the demo video. Durations are fixed seconds except the split span.
const FIXED = { intro: 4, steps: 8, pipeline: 14, outputs: 6, outro: 3 };

export function buildScenes(data) {
  const scenes = [];
  let start = 0;
  const add = (id, job, seconds) => {
    const end = start + Math.round(seconds * data.fps);
    scenes.push({ id, job, start, end });
    start = end;
  };
  add('intro', null, FIXED.intro);
  add('steps', null, FIXED.steps);
  data.jobs.forEach((job, index) => {
    add('pipeline', index, FIXED.pipeline);
    add('outputs', index, FIXED.outputs);
    add('split', index, (job.split.end - job.split.start) / job.split.speed);
  });
  add('outro', null, FIXED.outro);
  return { total: start, scenes };
}

export function sceneAt(timeline, frame) {
  const clamped = Math.min(Math.max(frame, 0), timeline.total - 1);
  const scene = timeline.scenes.find((s) => clamped < s.end);
  return { scene, local: clamped - scene.start };
}

export function splitTime(scene, local, split, fps) {
  return split.start + (local / fps) * split.speed;
}
