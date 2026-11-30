import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { clock } from '../tour/timeline.js';
import { buildScenes, sceneAt, splitTime } from './scenes.js';
import { poseAt } from './camera.js';

// Every visible element is set from the frame number alone, so captured frames are deterministic.
const data = JSON.parse(document.getElementById('demo-data').textContent);
const $ = (id) => document.getElementById(id);
const timeline = buildScenes(data);
const EXPLAIN = {
  audit: 'Memilih frame tajam dan mencatat kualitas rekaman',
  kamera: 'Menghitung posisi kamera tiap frame (structure-from-motion)',
  'sambung area': 'Menggabungkan model kamera yang berbagi frame menjadi satu area',
  depth: 'Memperkirakan jarak tiap piksel dengan DA3',
  TSDF: 'Menyatukan depth dari semua kamera menjadi satu permukaan',
  mesh: 'Membentuk mesh 3D dan render pratinjau',
  tour: 'Mengemas tour HTML offline dan denah draft',
};
const number = (v) => new Intl.NumberFormat('id-ID').format(v);
const fade = (local) => Math.min(1, local / (data.fps * 0.6));

function stageFacts(job, stage) {
  if (stage.name === 'audit') return `${number(job.frames)} frame dipilih dari video`;
  if (stage.name === 'kamera') return `${number(job.coverage.processed)} dari ${number(job.coverage.attempted)} frame terdaftar`;
  if (stage.name === 'sambung area') return `${number(job.areas)} area hasil gabungan, ${number(job.cameras.length)} kamera`;
  if (stage.name === 'depth') return `${number(job.cameras.length)} peta depth`;
  if (stage.name === 'tour') return `${number(job.outputs.length)} file hasil`;
  return '';
}
const duration = (stage) => (stage.seconds == null ? '' : `≈ ${clock(stage.seconds)}`);
const title = (job) => job.job_id;

const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(1);
renderer.setSize(1140, 960);
renderer.outputColorSpace = THREE.SRGBColorSpace;
$('model-pane').append(renderer.domElement);
const scene3d = new THREE.Scene();
scene3d.background = new THREE.Color('#202020');
const camera = new THREE.PerspectiveCamera(60, 1140 / 960, 0.01, 1000);
const models = [];

function decode(base64) {
  const binary = atob(base64), bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return bytes.buffer;
}

async function load() {
  const loader = new GLTFLoader();
  for (const job of data.jobs) {
    const gltf = await loader.parseAsync(decode(job.embedded_glb), '');
    gltf.scene.traverse((object) => {
      if (!object.isMesh) return;
      const colored = !!object.geometry.getAttribute('color');
      object.material = new THREE.MeshBasicMaterial({ vertexColors: colored, color: colored ? 0xffffff : 0xb7b9ae, side: THREE.DoubleSide });
    });
    gltf.scene.visible = false;
    scene3d.add(gltf.scene);
    models.push(gltf.scene);
  }
}

function show(id, local) {
  for (const node of document.querySelectorAll('.scene')) node.classList.toggle('active', node.id === id);
  $(id).style.opacity = fade(local);
}

function drawSteps(local) {
  const job = data.jobs[0], half = 4 * data.fps;
  $('input-facts').innerHTML = '';
  for (const [k, v] of [['File', job.video.split('/').pop()], ['Durasi', clock(job.video_duration)], ['Frame dipilih', number(job.frames)]]) {
    $('input-facts').insertAdjacentHTML('beforeend', `<dt>${k}</dt><dd></dd>`);
    $('input-facts').lastElementChild.textContent = v;
  }
  $('step-02').style.opacity = local < half ? 0.35 : 1;
  const done = local < half ? 0 : Math.ceil(((local - half) / half) * job.stages.length);
  $('progress-list').replaceChildren(...job.stages.map((stage, i) => {
    const li = document.createElement('li');
    li.textContent = stage.name;
    li.className = i < done ? 'done' : '';
    return li;
  }));
  return null;
}

function drawPipeline(job, local, length) {
  const per = length / job.stages.length, active = Math.min(job.stages.length - 1, Math.floor(local / per));
  $('pipeline-title').textContent = title(job);
  $('stack').replaceChildren(...job.stages.map((stage, i) => {
    const li = document.createElement('li');
    li.className = i < active ? 'done' : i === active ? 'active' : '';
    li.append(stage.name);
    const small = document.createElement('small');
    small.textContent = duration(stage);
    li.append(small);
    return li;
  }));
  const stage = job.stages[active];
  $('stage-explain').textContent = EXPLAIN[stage.name];
  $('stage-facts').textContent = stageFacts(job, stage);
  $('stage-note').textContent = stage.note || '';
  return stage.name;
}

function drawOutputs(job) {
  $('outputs-title').textContent = title(job);
  const groups = [['Mesh 3D', (f) => f.endsWith('.glb')], ['Denah draft', (f) => f.startsWith('denah/')],
    ['Tour HTML offline', (f) => f.startsWith('room_tour/')], ['Laporan', (f) => !f.endsWith('.glb') && !f.startsWith('denah/') && !f.startsWith('room_tour/')]];
  $('output-groups').replaceChildren(...groups.map(([name, match]) => {
    const div = document.createElement('div'), h = document.createElement('h3'), p = document.createElement('p');
    div.className = 'group'; h.textContent = name; p.textContent = job.outputs.filter(match).join('\n') || '—';
    p.style.whiteSpace = 'pre-line';
    div.append(h, p);
    return div;
  }));
}

function drawSplit(index, job, scene, local) {
  const t = splitTime(scene, local, job.split, data.fps);
  const pose = poseAt(job.cameras, t);
  models.forEach((model, i) => { model.visible = i === index; });
  camera.position.fromArray(pose.position);
  camera.quaternion.fromArray(pose.quaternion);
  camera.fov = pose.fov;
  camera.updateProjectionMatrix();
  renderer.render(scene3d, camera);
  $('split-title').textContent = title(job);
  $('split-clock').textContent = `Detik video ${clock(t)}`;
  $('split-speed').textContent = job.split.speed === 1 ? '' : `×${job.split.speed}`;
  $('gap-label').hidden = !pose.gap;
  if (pose.gap) $('gap-label').textContent = `Tidak terekonstruksi ${clock(pose.gap.start)}–${clock(pose.gap.end)}`;
  return pose.gap;
}

window.seek = (frame) => {
  const { scene, local } = sceneAt(timeline, frame);
  const job = scene.job == null ? null : data.jobs[scene.job];
  show(scene.id, local);
  $('replay').hidden = !['steps', 'pipeline'].includes(scene.id);
  let stage = null, gap = null;
  if (scene.id === 'intro') $('intro-line').textContent = data.intro;
  if (scene.id === 'steps') drawSteps(local);
  if (scene.id === 'pipeline') stage = drawPipeline(job, local, scene.end - scene.start);
  if (scene.id === 'outputs') drawOutputs(job);
  if (scene.id === 'split') gap = drawSplit(scene.job, job, scene, local);
  window.__DEMO_STATE__ = { scene: scene.id, job: scene.job, stage, gap };
};
// Layout gate for the renderer: visible text that overlaps other text or leaves the 1920x1080 frame.
window.__DEMO_LAYOUT__ = () => {
  const issues = [];
  for (const scene of timeline.scenes) {
    for (const frame of [scene.start + Math.round(data.fps), Math.floor((scene.start + scene.end) / 2), scene.end - 1]) {
      window.seek(frame);
      const boxes = [];
      for (const el of document.querySelectorAll('#stage *')) {
        if (![...el.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim()) || !el.getClientRects().length) continue;
        if (getComputedStyle(el).visibility === 'hidden') continue;
        const range = document.createRange();
        range.selectNodeContents(el);
        const r = range.getBoundingClientRect(), name = `${el.id || el.tagName.toLowerCase()} "${el.textContent.trim().slice(0, 30)}"`;
        if (r.left < 0 || r.top < 0 || r.right > 1920 || r.bottom > 1080) issues.push(`${scene.id}@${frame}: ${name} leaves the frame`);
        const p = data.pane;  // ffmpeg paints the source video over this rectangle in the split scene
        if (scene.id === 'split' && r.right > p.x && r.left < p.x + p.w && r.bottom > p.y && r.top < p.y + p.h) issues.push(`${scene.id}@${frame}: ${name} is under the video overlay`);
        boxes.push({ el, name, r });
      }
      boxes.forEach((a, i) => boxes.slice(i + 1).forEach((b) => {
        if (a.el.contains(b.el) || b.el.contains(a.el)) return;
        const x = Math.min(a.r.right, b.r.right) - Math.max(a.r.left, b.r.left), y = Math.min(a.r.bottom, b.r.bottom) - Math.max(a.r.top, b.r.top);
        if (x > 2 && y > 2) issues.push(`${scene.id}@${frame}: ${a.name} overlaps ${b.name}`);
      }));
    }
  }
  window.seek(0);
  return [...new Set(issues)];
};
window.__DEMO_FRAMES__ = timeline.total;
window.__DEMO_TIMELINE__ = timeline;
load().then(() => { window.seek(0); window.__DEMO_READY__ = true; })
  .catch((error) => { window.__DEMO_ERROR__ = String(error?.message || error); });
