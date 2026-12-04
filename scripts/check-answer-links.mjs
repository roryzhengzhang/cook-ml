// Checks every "Check yourself" question that links to its answer.
// Run after `npm run build`:  node scripts/check-answer-links.mjs
//
// For each <p data-answer data-from data-to> in a built page, it opens the target page
// in dist/ and checks that the #anchor exists and that data-from, then data-to, appear
// in the page's readable text. It matches the text the same way public/check-yourself.js
// does (whitespace collapsed, case and curly quotes ignored, math source and question
// cards skipped). It also warns when data-from appears more than once, because the
// browser highlights the first match.
import { readFileSync, readdirSync, statSync, existsSync } from 'node:fs';
import { join, relative } from 'node:path';
import { fromHtml } from 'hast-util-from-html';
import { select, selectAll } from 'hast-util-select';

const DIST = new URL('../dist/', import.meta.url).pathname;
const MAX_SPAN = 3000;

const fold = (ch) => ({ '‘': "'", '’': "'", '“': '"', '”': '"', '–': '-', '—': '-', ' ': ' ' })[ch] ?? ch;
const normalize = (s) => [...s].map(fold).join('').replace(/\s+/g, ' ').trim().toLowerCase();

const classes = (node) => [node.properties?.className ?? []].flat();
const skip = (node) =>
  node.type === 'element' &&
  (['script', 'style'].includes(node.tagName) ||
    classes(node).includes('katex-mathml') ||
    classes(node).includes('cm-collapse-icon') ||
    (node.tagName === 'aside' && classes(node).includes('cm-iq')));

const textOf = (node) => {
  if (node.type === 'text') return node.value;
  if (skip(node) || !node.children) return '';
  return node.children.map(textOf).join('');
};

const pages = new Map();
const load = (path) => {
  if (!pages.has(path)) {
    const file = join(DIST, path, path.endsWith('.html') ? '' : 'index.html');
    if (!existsSync(file)) return pages.set(path, null).get(path);
    const tree = fromHtml(readFileSync(file, 'utf8'));
    const content = select('.sl-markdown-content', tree);
    const ids = new Set(selectAll('[id]', tree).map((n) => String(n.properties.id)));
    pages.set(path, { tree, ids, text: content ? normalize(textOf(content)) : '' });
  }
  return pages.get(path);
};

const htmlFiles = (dir) =>
  readdirSync(dir).flatMap((name) => {
    const p = join(dir, name);
    return statSync(p).isDirectory() ? htmlFiles(p) : name.endsWith('.html') ? [p] : [];
  });

let checked = 0;
let errors = 0;
let warnings = 0;
let unlinked = 0;

for (const file of htmlFiles(DIST)) {
  const tree = fromHtml(readFileSync(file, 'utf8'));
  const page = '/' + relative(DIST, file).replace(/index\.html$/, '');
  for (const q of selectAll('.sl-markdown-content aside.cm-iq > p', tree)) {
    const question = textOf(q).trim();
    const { dataAnswer: answer, dataFrom: from, dataTo: to } = q.properties;
    if (!answer) {
      unlinked++;
      console.log(`unlinked  ${page}  ${question}`);
      continue;
    }
    checked++;
    const problems = [];
    const note = [];
    const url = new URL(answer, `http://site${page}`);
    const target = load(decodeURIComponent(url.pathname));
    if (!target) {
      problems.push(`page not found: ${url.pathname}`);
    } else {
      const id = decodeURIComponent(url.hash.slice(1));
      if (id && !target.ids.has(id)) problems.push(`anchor not found: #${id}`);
      if (!from) problems.push('missing data-from');
      else {
        const a = normalize(from);
        const start = target.text.indexOf(a);
        if (start < 0) problems.push(`data-from not found: "${from}"`);
        else {
          if (target.text.indexOf(a, start + 1) >= 0) note.push(`data-from appears more than once: "${from}"`);
          if (to) {
            const b = normalize(to);
            const end = target.text.indexOf(b, start);
            if (end < 0) problems.push(`data-to not found after data-from: "${to}"`);
            else if (end + b.length - start > MAX_SPAN) note.push(`passage is long (${end + b.length - start} chars)`);
          }
        }
      }
    }
    for (const p of problems) {
      errors++;
      console.log(`ERROR  ${page}  ${question}\n       ${p}`);
    }
    for (const n of note) {
      warnings++;
      console.log(`warn   ${page}  ${question}\n       ${n}`);
    }
  }
}

console.log(`\n${checked} linked questions checked, ${errors} errors, ${warnings} warnings, ${unlinked} unlinked.`);
process.exit(errors ? 1 : 0);
