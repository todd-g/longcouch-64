// Each repository has its own stable document numbers.
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

const directory = 'cpu/llp';
const notes = new Map();
function fail(reason) {
  console.error(reason);
  process.exitCode = 1;
}
for (const file of readdirSync(directory)) {
  if (!file.endsWith('.md')) continue;
  const id = /^(\d{4})-[\w-]+\.(explainer|spec|decision|guide|research)\.md$/.exec(file)?.[1];
  if (!id || notes.has(id)) fail('Invalid or duplicate LLP number in ' + file);
  const text = readFileSync(join(directory, file), 'utf8');
  const anchors = [...text.matchAll(/^### (D\d+)$/gm)].map(m => m[1].toLowerCase());
  if (new Set(anchors).size !== anchors.length) fail('Duplicate decision in ' + file);
  notes.set(id, new Set(anchors));
}
if (!notes.has('0000')) fail('Missing LLP index');
let count = 0;
for (const root of ['cpu/src', 'cpu/tests', 'sdk', 'demo']) {
  for (const path of readdirSync(root, { recursive: true })) {
    if (!/\.(rs|html|[cm]?[jt]s)$/.test(path)) continue;
    const file = join(root, path);
    const lines = readFileSync(file, 'utf8').split('\n');
    for (const [index, line] of lines.entries()) {
      for (const match of line.matchAll(/@ref LLP\b\s*(\S*)/g)) {
        const [, id, decision] = /^(\d{4})(?:#(d\d+))?$/.exec(match[1]) ?? [];
        if (!notes.has(id) || (decision && !notes.get(id).has(decision))) {
          fail(file + ':' + (index + 1) + ' unresolved LLP reference ' + match[1]);
        }
        count++;
      }
    }
  }
}
if (!count) fail('No source references found');
console.log('Checked ' + count + ' references against ' + notes.size + ' LLP notes');
