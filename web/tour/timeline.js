// Recording-order view of separate components. Times come from the source video;
// nothing here moves, merges or interpolates component coordinates.

export function buildTimeline(components, gapSeconds = 2) {
  const segments = [];
  components.forEach((component, order) => {
    const cameras = component.cameras || [];
    if (cameras.length < 2) return;
    let first = 0;
    for (let i = 1; i <= cameras.length; i += 1) {
      if (i < cameras.length && cameras[i].time - cameras[i - 1].time <= gapSeconds) continue;
      const start = cameras[first].time, end = cameras[i - 1].time;
      if (end > start) segments.push({ componentId: component.id, start, end, first, last: i - 1, order });
      first = i;
    }
  });
  segments.sort((a, b) => a.start - b.start || a.order - b.order || a.first - b.first);
  // Measure from the furthest covered time so a short segment inside a longer one hides no footage.
  const gaps = [];
  let covered = segments[0]?.end ?? 0;
  for (let i = 1; i < segments.length; i += 1) {
    const previous = segments[i - 1], next = segments[i];
    if (next.start > covered) {
      gaps.push({ start: covered, end: next.start, kind: previous.componentId === next.componentId ? 'internal' : 'unconnected', after: i - 1, before: i });
    }
    covered = Math.max(covered, next.end);
  }
  return {
    duration: segments.reduce((max, segment) => Math.max(max, segment.end), 0),
    segments: segments.map(({ order, ...segment }) => segment),
    gaps,
  };
}

export function segmentAt(timeline, seconds) {
  const index = timeline.segments.findIndex((segment) => seconds <= segment.end);
  return index === -1 ? timeline.segments.length - 1 : index;
}

export function clock(seconds) {
  const whole = Math.round(seconds);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`;
}

export function gapLabel(gap) {
  if (gap.kind === 'internal') return `Jeda sumber ${clock(gap.start)}–${clock(gap.end)} · lintasan tidak diinterpolasi`;
  if (gap.end - gap.start < 1) return `Pindah komponen di ${clock(gap.start)} · tidak tersambung`;
  return `Jeda ${clock(gap.start)}–${clock(gap.end)} · tidak tersambung`;
}
