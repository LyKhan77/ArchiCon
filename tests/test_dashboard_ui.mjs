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

test('dashboard groups the Hybrid stages and links a stopped job to the capture report', async () => {
  const [html, js, css] = await Promise.all([
    read('web/dashboard/index.html'),
    read('web/dashboard/dashboard.js'),
    read('web/dashboard/dashboard.css'),
  ]);
  assert.match(js, /\['audit','Audit video','S02_'\]/);
  assert.match(js, /\['trajectory','Lintasan LingBot','S02T'\]/);
  assert.match(js, /\['world','Penyatuan satu dunia','S06H'\]/);
  assert.match(html, /Unduh laporan Kualitas Rekaman/);
  assert.match(js, /stop-capture-report/);
  for (const text of [html, js, css]) assert.doesNotMatch(text, /loop-check|awaiting_loop|cek loop/i);
});

test('dashboard exposes storage compaction with a dry-run confirmation', async () => {
  const [html, js] = await Promise.all([read('web/dashboard/index.html'), read('web/dashboard/dashboard.js')]);
  assert.match(html, /id="compact-storage"/);
  assert.match(html, /Ringkas storage/);
  assert.match(js, /\/compact/);
  assert.match(js, /Refinement setelah ini menghitung ulang depth \(GPU\) dan surface\./);
  assert.match(js, /Diringkas: −/);
});
