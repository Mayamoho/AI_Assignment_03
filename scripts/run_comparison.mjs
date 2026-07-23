/* Head-to-head comparison: the SAME VANET detection problem solved by five
 * search methods (GA, PSO, ABC, ACO, GP) plus the no-search GNB control.
 *
 *   node scripts/run_comparison.mjs [seed ...]
 *
 * Writes results/comparison.json and prints the table quoted in the report.
 * Same engine.js the web app runs, so the app and the report cannot disagree.
 */
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { writeFileSync, mkdirSync } from 'node:fs';

const require = createRequire(import.meta.url);
const here = dirname(fileURLToPath(import.meta.url));
const Engine = require(join(here, '..', 'webapp', 'engine.js'));

const argSeeds = process.argv.slice(2).map(Number).filter((n) => !Number.isNaN(n));
const SEEDS = argSeeds.length ? argSeeds : [2026, 7, 13, 42, 101];
const GENS = 120;

const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
const std = (a) => {
  const m = mean(a);
  return Math.sqrt(mean(a.map((x) => (x - m) * (x - m))));
};
const pad = (s, n) => String(s).padStart(n);

console.log(`Running ${SEEDS.length} seeds x ${GENS} generations x 5 search methods...`);
const runs = [];
for (const seed of SEEDS) {
  const t = Date.now();
  runs.push(Engine.runComparison({ seed, gens: GENS }));
  console.log(`  seed ${seed} done in ${((Date.now() - t) / 1000).toFixed(1)}s`);
}

mkdirSync(join(here, '..', 'results'), { recursive: true });
writeFileSync(
  join(here, '..', 'results', 'comparison.json'),
  JSON.stringify({ seeds: SEEDS, generations: GENS, runs }, null, 1),
);

const families = runs[0].results.map((r) => r.family);
const block = (run, fam, mode) => {
  const row = run.results.find((x) => x.family === fam);
  return row[mode] || row.frozen;
};
const pull = (fam, mode, set, metric) =>
  runs.map((r) => {
    const b = block(r, fam, mode);
    return set ? b[set][metric] : b[metric];
  });

console.log(`\nCO-EVOLVED detectors, mean over ${SEEDS.length} seeds`);
console.log('family | F1 naive | F1 adapt |  drift | Acc adapt | MCC adapt | cost | features');
for (const fam of families) {
  const fn = mean(pull(fam, 'coevolved', 'naive', 'f1'));
  const fa = mean(pull(fam, 'coevolved', 'adaptive', 'f1'));
  const aa = mean(pull(fam, 'coevolved', 'adaptive', 'accuracy'));
  const ma = mean(pull(fam, 'coevolved', 'adaptive', 'mcc'));
  const c = mean(pull(fam, 'coevolved', null, 'cost'));
  const nf = mean(runs.map((r) => block(r, fam, 'coevolved').features.length));
  const d = fa - fn;
  console.log(
    `${pad(fam, 6)} | ${pad(fn.toFixed(3), 8)} | ${pad(fa.toFixed(3), 8)} | ` +
    `${pad((d >= 0 ? '+' : '') + d.toFixed(3), 6)} | ${pad(aa.toFixed(3), 9)} | ` +
    `${pad(ma.toFixed(3), 9)} | ${pad(c.toFixed(1), 4)} | ${pad(nf.toFixed(1), 8)}`,
  );
}

console.log('\nDoes co-evolution help? (F1 against adaptive attackers)');
console.log('family | co-evolved | trained on frozen attackers | gain');
for (const fam of families) {
  if (fam === 'GNB') continue;
  const co = mean(pull(fam, 'coevolved', 'adaptive', 'f1'));
  const fr = mean(pull(fam, 'frozen', 'adaptive', 'f1'));
  console.log(
    `${pad(fam, 6)} | ${pad(co.toFixed(3), 10)} | ${pad(fr.toFixed(3), 27)} | ` +
    `${pad((co - fr >= 0 ? '+' : '') + (co - fr).toFixed(3), 5)}`,
  );
}

console.log('\nStability across seeds (std dev of F1 on adaptive attackers)');
for (const fam of families) {
  console.log(`  ${pad(fam, 6)}  ${std(pull(fam, 'coevolved', 'adaptive', 'f1')).toFixed(3)}`);
}

console.log(`\nExample champion rule per family (seed ${SEEDS[0]}):`);
for (const row of runs[0].results) {
  const b = row.coevolved || row.frozen;
  console.log(`  ${pad(row.family, 5)}: ${b.rule}`);
}
console.log('\n-> results/comparison.json');
