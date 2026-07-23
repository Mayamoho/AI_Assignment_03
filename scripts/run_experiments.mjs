/* Headless runner: produces the numbers quoted in the LaTeX report.
 * Usage: node scripts/run_experiments.mjs [seeds...]
 * Writes results/results.json and prints a summary table.
 */
import { createRequire } from 'module';
import { writeFileSync, mkdirSync } from 'fs';
import { dirname, join } from 'path';
import { fileURLToPath } from 'url';

const require = createRequire(import.meta.url);
const here = dirname(fileURLToPath(import.meta.url));
const Engine = require(join(here, '..', 'webapp', 'engine.js'));

const seeds = process.argv.slice(2).length
  ? process.argv.slice(2).map(Number)
  : [2026, 7, 13, 42, 101];

const GENS = 120;
const pct = (x) => (100 * x).toFixed(1);

console.log(`Running ${seeds.length} seeds x ${GENS} generations ...`);
const t0 = Date.now();
const runs = seeds.map((seed) => Engine.runExperiment({ seed, gens: GENS }));
console.log(`done in ${((Date.now() - t0) / 1000).toFixed(1)} s\n`);

function agg(pick) {
  const vals = runs.map(pick);
  return { mean: Engine.mean(vals), std: Engine.std(vals) };
}

const rows = [
  ['Detector', 'F1 naive', 'F1 adaptive', 'Recall adapt', 'FPR adapt', 'Cost', 'Size'],
];
for (const [key, label] of [
  ['gnbAll', 'GNB, all 20 features'],
  ['staticGP', 'GP vs naive, frozen'],
  ['coevolved', 'GP co-evolved (ours)'],
]) {
  const f1n = agg((r) => r[key].naive.f1);
  const f1a = agg((r) => r[key].adaptive.f1);
  const rec = agg((r) => r[key].adaptive.recall);
  const fpr = agg((r) => r[key].adaptive.fpr);
  const cost = agg((r) => r[key].cost);
  const size = agg((r) => r[key].size);
  rows.push([
    label,
    `${pct(f1n.mean)} +- ${pct(f1n.std)}`,
    `${pct(f1a.mean)} +- ${pct(f1a.std)}`,
    `${pct(rec.mean)} +- ${pct(rec.std)}`,
    `${pct(fpr.mean)} +- ${pct(fpr.std)}`,
    `${cost.mean.toFixed(1)}/${Engine.MAXCOST}`,
    `${size.mean.toFixed(1)}`,
  ]);
}

const w = rows[0].map((_, c) => Math.max(...rows.map((r) => r[c].length)));
for (const r of rows) console.log(r.map((c, i) => c.padEnd(w[i])).join('  |  '));

console.log('\nEvolved rules (one per seed):');
runs.forEach((r) => {
  console.log(`  seed ${String(r.seed).padStart(4)}  cost ${r.coevolved.cost}  ` +
    `F1adapt ${pct(r.coevolved.adaptive.f1)}  ${r.coevolved.rule}`);
});

const first = runs[0];
const last = first.history[first.history.length - 1];
console.log(`\nAttacker adaptation (seed ${first.seed}):`);
console.log(`  gen 1   mean evasion ${pct(first.history[0].evasion)}%  ` +
  `mean utility ${pct(first.history[0].utility)}%`);
console.log(`  gen ${last.gen}  mean evasion ${pct(last.evasion)}%  ` +
  `mean utility ${pct(last.utility)}%`);

mkdirSync(join(here, '..', 'results'), { recursive: true });
writeFileSync(
  join(here, '..', 'results', 'results.json'),
  JSON.stringify({ seeds, generations: GENS, runs }, null, 2)
);
console.log('\nwrote results/results.json');
