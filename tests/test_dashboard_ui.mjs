import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

const root = new URL('../', import.meta.url);
const read = path => readFile(new URL(path, root), 'utf8');

test('dashboard exposes the simple global review session contract', async () => {
  const [html, js, css] = await Promise.all([
    read('web/dashboard/index.html'),
    read('web/dashboard/dashboard.js'),
    read('web/dashboard/dashboard.css'),
  ]);
  assert.match(html, /id="review-session"/);
  assert.match(html, /value="accept"/);
  assert.match(html, /value="needs_review"/);
  assert.match(html, /value="reject"/);
  assert.match(html, /id="review-reason"/);
  assert.match(js, /\/review/);
  assert.match(js, /accepted_partial/);
  assert.match(css, /review-session/);
});

test('dashboard exposes the loop-check card, decision endpoint and browser notification', async () => {
  const [html, js, css] = await Promise.all([
    read('web/dashboard/index.html'),
    read('web/dashboard/dashboard.js'),
    read('web/dashboard/dashboard.css'),
  ]);
  assert.match(html, /id="loop-check"/);
  assert.match(html, /Setujui, lanjut depth/);
  assert.match(html, /Tolak, pakai baseline/);
  assert.match(html, /Aktifkan notifikasi/);
  assert.match(js, /\/loop-check/);
  assert.match(js, /awaiting_loop_check/);
  assert.match(js, /Menunggu cek loop/);
  assert.match(js, /Notification\.requestPermission/);
  assert.match(js, /\(!\) /);
  assert.match(css, /loop-check/);
});

test('dashboard exposes storage compaction with a dry-run confirmation', async () => {
  const [html, js] = await Promise.all([read('web/dashboard/index.html'), read('web/dashboard/dashboard.js')]);
  assert.match(html, /id="compact-storage"/);
  assert.match(html, /Ringkas storage/);
  assert.match(js, /\/compact/);
  assert.match(js, /Refinement setelah ini menghitung ulang depth \(GPU\) dan surface\./);
  assert.match(js, /Diringkas: −/);
});
