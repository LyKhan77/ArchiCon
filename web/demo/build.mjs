#!/usr/bin/env node
// Bundle the demo composition page into one self-contained HTML file (meshes and fonts embedded).
import { readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const web = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const root = path.dirname(web);
const args = Object.fromEntries(process.argv.slice(2).reduce((pairs, v, i, all) => (i % 2 ? pairs : [...pairs, [v, all[i + 1]]]), []));
const safe = (value) => value.replace(/<\/script/gi, '<\\/script').replace(/\u2028/g, '\\u2028').replace(/\u2029/g, '\\u2029');

try {
  if (!args['--data'] || !args['--output']) throw new Error('Usage: node web/demo/build.mjs --data DIR/demo-data.json --output DIR/index.html');
  const data = JSON.parse(await readFile(args['--data'], 'utf8'));
  if (data.schema_version !== 1 || !data.jobs?.length) throw new Error('Expected schema_version 1 and at least one job');
  for (const job of data.jobs) {
    const file = path.resolve(root, job.mesh);
    if (!file.startsWith(root + path.sep)) throw new Error(`${job.job_id}: mesh escapes workspace`);
    const mesh = await readFile(file);
    if (mesh.toString('ascii', 0, 4) !== 'glTF') throw new Error(`${job.job_id}: mesh is not a GLB`);
    job.embedded_glb = mesh.toString('base64');
  }
  const bundle = await build({ entryPoints: [path.join(web, 'demo/main.js')], bundle: true, format: 'iife', platform: 'browser', target: ['es2020'], minify: true, legalComments: 'inline', write: false });
  const [template, css, threeLicense, regular, light, fontLicense] = await Promise.all([
    readFile(path.join(web, 'demo/index.html'), 'utf8'), readFile(path.join(web, 'demo/style.css'), 'utf8'),
    readFile(path.join(web, 'node_modules/three/LICENSE'), 'utf8'),
    readFile(path.join(web, 'dashboard/fonts/IBMPlexSans-Regular.woff2')), readFile(path.join(web, 'dashboard/fonts/IBMPlexSans-Light.woff2')),
    readFile(path.join(web, 'dashboard/fonts/OFL.txt'), 'utf8'),
  ]);
  const style = css.replace('/*__FONT_REGULAR__*/', () => regular.toString('base64')).replace('/*__FONT_LIGHT__*/', () => light.toString('base64'))
    + `\n/* IBM Plex Sans license\n${fontLicense.replace(/\*\//g, '* /')}\n*/`;
  const html = template.replace('/*__STYLE__*/', () => style)
    .replace('/*__DATA__*/', () => safe(JSON.stringify(data).replace(/</g, '\\u003c')))
    .replace('/*__BUNDLE__*/', () => safe(`/* Three.js license\n${threeLicense.replace(/\*\//g, '* /')}\n*/\n${bundle.outputFiles[0].text}`));
  await writeFile(args['--output'], html, { flag: 'wx' });
  console.log(`Built ${args['--output']} (${(Buffer.byteLength(html) / 1048576).toFixed(1)} MiB), ${data.jobs.length} job(s).`);
} catch (error) { console.error(`Build failed: ${error.message}`); process.exitCode = 1; }
