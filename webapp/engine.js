/* ============================================================================
 * engine.js — Population-based / swarm algorithm engines for AI Lab 3.
 * Runs unchanged in the browser (attaches to globalThis.Engine) and in Node
 * (module.exports), so the figures quoted in the report come from the same code
 * the web app runs.
 *
 * Contents
 *   1. Seeded RNG + small numeric helpers
 *   2. Benchmark landscapes (Sphere / Rastrigin / Ackley)  -> GA & PSO labs
 *   3. GA lab   (real-valued, selectable selection operator)
 *   4. PSO lab  (canonical velocity update)
 *   5. ACO lab  (TSP, pheromone + evaporation)
 *   6. VANET beacon-anomaly world (the established problem)
 *   7. Genetic Programming detectors (symbolic scoring rules)
 *   8. Adversarial co-evolution (detectors vs evasive attackers)
 *   9. Baselines: Gaussian Naive Bayes (all features), static (frozen) GP
 * ==========================================================================*/
(function (root) {
  'use strict';

  /* ---------- 1. RNG + helpers ------------------------------------------ */

  function makeRng(seed) {
    let s = seed >>> 0;
    const rng = function () {
      s |= 0; s = (s + 0x6d2b79f5) | 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    rng.normal = function () {
      let u = 0, v = 0;
      while (u === 0) u = rng();
      while (v === 0) v = rng();
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    };
    rng.int = (n) => Math.floor(rng() * n);
    rng.pick = (arr) => arr[Math.floor(rng() * arr.length)];
    return rng;
  }

  const clamp = (x, lo, hi) => (x < lo ? lo : x > hi ? hi : x);
  const mean = (a) => a.reduce((s, x) => s + x, 0) / (a.length || 1);
  const std = (a) => {
    const m = mean(a);
    return Math.sqrt(mean(a.map((x) => (x - m) * (x - m))));
  };

  /* ---------- 2. Benchmark landscapes ----------------------------------- */
  /* Minimisation problems on [-bound, bound]^2. The labs maximise
     fitness = -f(x, y) so "up" is always "better" on every chart.           */

  const LANDSCAPES = {
    sphere: {
      name: 'Sphere (unimodal)',
      bound: 5.12,
      f: (x, y) => x * x + y * y,
    },
    rastrigin: {
      name: 'Rastrigin (many local optima)',
      bound: 5.12,
      f: (x, y) =>
        20 + x * x - 10 * Math.cos(2 * Math.PI * x) + y * y - 10 * Math.cos(2 * Math.PI * y),
    },
    ackley: {
      name: 'Ackley (flat basin, sharp well)',
      bound: 5.12,
      f: (x, y) =>
        -20 * Math.exp(-0.2 * Math.sqrt(0.5 * (x * x + y * y))) -
        Math.exp(0.5 * (Math.cos(2 * Math.PI * x) + Math.cos(2 * Math.PI * y))) +
        20 + Math.E,
    },
  };

  /* ---------- 3. GA lab -------------------------------------------------- */

  class GALab {
    constructor(opts) {
      const o = opts || {};
      this.landscape = LANDSCAPES[o.landscape || 'rastrigin'];
      this.popSize = o.popSize || 40;
      this.selection = o.selection || 'tournament'; // tournament | roulette | rank
      this.tournamentK = o.tournamentK || 3;
      this.crossoverRate = o.crossoverRate == null ? 0.9 : o.crossoverRate;
      this.mutationRate = o.mutationRate == null ? 0.15 : o.mutationRate;
      this.mutationSigma = o.mutationSigma == null ? 0.35 : o.mutationSigma;
      this.elitism = o.elitism == null ? 2 : o.elitism;
      this.immigration = o.immigration == null ? 0 : o.immigration;
      this.rng = makeRng(o.seed || 7);
      this.reset();
    }

    reset() {
      const b = this.landscape.bound;
      this.gen = 0;
      this.history = [];
      this.pop = [];
      for (let i = 0; i < this.popSize; i++) {
        this.pop.push({ x: (this.rng() * 2 - 1) * b, y: (this.rng() * 2 - 1) * b, fit: 0 });
      }
      this.evaluate();
    }

    evaluate() {
      for (const ind of this.pop) ind.fit = -this.landscape.f(ind.x, ind.y);
      this.pop.sort((a, b) => b.fit - a.fit);
      this.best = { ...this.pop[0] };
    }

    // Selection pressure is the knob the slide deck calls out: it decides how
    // fast diversity collapses (premature convergence) vs how fast we improve.
    select() {
      const p = this.pop;
      if (this.selection === 'tournament') {
        let best = null;
        for (let i = 0; i < this.tournamentK; i++) {
          const c = p[this.rng.int(p.length)];
          if (!best || c.fit > best.fit) best = c;
        }
        return best;
      }
      if (this.selection === 'rank') {
        // p is fitness-sorted: rank n for the best, 1 for the worst.
        const n = p.length;
        const total = (n * (n + 1)) / 2;
        let r = this.rng() * total;
        for (let i = 0; i < n; i++) {
          r -= n - i;
          if (r <= 0) return p[i];
        }
        return p[n - 1];
      }
      // Roulette needs non-negative shares: shift by the worst fitness.
      const worst = p[p.length - 1].fit;
      const shares = p.map((ind) => ind.fit - worst + 1e-9);
      const total = shares.reduce((s, v) => s + v, 0);
      let r = this.rng() * total;
      for (let i = 0; i < p.length; i++) {
        r -= shares[i];
        if (r <= 0) return p[i];
      }
      return p[p.length - 1];
    }

    step() {
      const b = this.landscape.bound;
      const next = this.pop.slice(0, this.elitism).map((ind) => ({ ...ind }));
      // Immigration: the slide deck's last diversity mechanism. Fresh random
      // individuals each generation, so the population cannot go fully uniform
      // even under crushing selection pressure.
      for (let i = 0; i < this.immigration && next.length < this.popSize; i++) {
        next.push({ x: (this.rng() * 2 - 1) * b, y: (this.rng() * 2 - 1) * b, fit: 0 });
      }
      while (next.length < this.popSize) {
        const p1 = this.select();
        const p2 = this.select();
        let cx, cy;
        if (this.rng() < this.crossoverRate) {
          const a = this.rng();                    // whole-arithmetic (blend) crossover
          cx = a * p1.x + (1 - a) * p2.x;
          cy = a * p1.y + (1 - a) * p2.y;
        } else {
          cx = p1.x; cy = p1.y;
        }
        if (this.rng() < this.mutationRate) cx += this.rng.normal() * this.mutationSigma;
        if (this.rng() < this.mutationRate) cy += this.rng.normal() * this.mutationSigma;
        next.push({ x: clamp(cx, -b, b), y: clamp(cy, -b, b), fit: 0 });
      }
      this.pop = next;
      this.evaluate();
      this.gen++;
      const diversity = mean([std(this.pop.map((i) => i.x)), std(this.pop.map((i) => i.y))]);
      this.history.push({
        gen: this.gen,
        best: this.best.fit,
        mean: mean(this.pop.map((i) => i.fit)),
        diversity,
      });
      return this.history[this.history.length - 1];
    }
  }

  /* ---------- 4. PSO lab ------------------------------------------------- */

  class PSOLab {
    constructor(opts) {
      const o = opts || {};
      this.landscape = LANDSCAPES[o.landscape || 'rastrigin'];
      this.n = o.n || 30;
      this.w = o.w == null ? 0.72 : o.w;
      this.c1 = o.c1 == null ? 1.5 : o.c1;
      this.c2 = o.c2 == null ? 1.5 : o.c2;
      this.vmax = o.vmax == null ? 2.0 : o.vmax;
      this.rng = makeRng(o.seed || 11);
      this.reset();
    }

    reset() {
      const b = this.landscape.bound;
      this.iter = 0;
      this.history = [];
      this.particles = [];
      for (let i = 0; i < this.n; i++) {
        const x = (this.rng() * 2 - 1) * b;
        const y = (this.rng() * 2 - 1) * b;
        const f = -this.landscape.f(x, y);
        this.particles.push({
          x, y,
          vx: (this.rng() * 2 - 1) * 0.5,
          vy: (this.rng() * 2 - 1) * 0.5,
          px: x, py: y, pfit: f, fit: f,
          trail: [[x, y]],
        });
      }
      const top = this.particles.reduce((a, p) => (p.fit > a.fit ? p : a), this.particles[0]);
      this.gbest = { x: top.x, y: top.y, fit: top.fit };
    }

    step() {
      const b = this.landscape.bound;
      for (const p of this.particles) {
        const r1 = this.rng(), r2 = this.rng();
        // v = w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x)   [slide-deck form]
        p.vx = this.w * p.vx + this.c1 * r1 * (p.px - p.x) + this.c2 * r2 * (this.gbest.x - p.x);
        p.vy = this.w * p.vy + this.c1 * r2 * (p.py - p.y) + this.c2 * r1 * (this.gbest.y - p.y);
        p.vx = clamp(p.vx, -this.vmax, this.vmax);
        p.vy = clamp(p.vy, -this.vmax, this.vmax);
        p.x = clamp(p.x + p.vx, -b, b);
        p.y = clamp(p.y + p.vy, -b, b);
        p.fit = -this.landscape.f(p.x, p.y);
        if (p.fit > p.pfit) { p.pfit = p.fit; p.px = p.x; p.py = p.y; }
        if (p.fit > this.gbest.fit) this.gbest = { x: p.x, y: p.y, fit: p.fit };
        p.trail.push([p.x, p.y]);
        if (p.trail.length > 18) p.trail.shift();
      }
      this.iter++;
      this.history.push({
        gen: this.iter,
        best: this.gbest.fit,
        mean: mean(this.particles.map((p) => p.fit)),
        diversity: mean([std(this.particles.map((p) => p.x)), std(this.particles.map((p) => p.y))]),
      });
      return this.history[this.history.length - 1];
    }
  }

  /* ---------- 5. ACO lab (TSP) ------------------------------------------ */

  class ACOLab {
    constructor(opts) {
      const o = opts || {};
      this.nCities = o.nCities || 18;
      this.nAnts = o.nAnts || 20;
      this.alpha = o.alpha == null ? 1.0 : o.alpha;   // pheromone weight
      this.beta = o.beta == null ? 3.0 : o.beta;      // heuristic (1/d) weight
      this.rho = o.rho == null ? 0.5 : o.rho;         // evaporation rate
      this.Q = o.Q == null ? 100 : o.Q;
      this.rng = makeRng(o.seed || 23);
      this.cities = [];
      for (let i = 0; i < this.nCities; i++) {
        this.cities.push({ x: 0.06 + this.rng() * 0.88, y: 0.08 + this.rng() * 0.84 });
      }
      this.dist = [];
      for (let i = 0; i < this.nCities; i++) {
        this.dist.push([]);
        for (let j = 0; j < this.nCities; j++) {
          const dx = this.cities[i].x - this.cities[j].x;
          const dy = this.cities[i].y - this.cities[j].y;
          this.dist[i][j] = Math.sqrt(dx * dx + dy * dy);
        }
      }
      this.reset();
    }

    tourLength(t) {
      let d = 0;
      for (let i = 0; i < t.length; i++) d += this.dist[t[i]][t[(i + 1) % t.length]];
      return d;
    }

    nearestNeighbourTour() {
      const unvisited = new Set(Array.from({ length: this.nCities }, (_, i) => i));
      let cur = 0;
      unvisited.delete(0);
      const tour = [0];
      while (unvisited.size) {
        let best = -1, bd = Infinity;
        for (const c of unvisited) if (this.dist[cur][c] < bd) { bd = this.dist[cur][c]; best = c; }
        tour.push(best); unvisited.delete(best); cur = best;
      }
      return tour;
    }

    reset() {
      this.iter = 0;
      this.history = [];
      this.tau = this.dist.map((row) => row.map(() => 1));
      this.bestTour = null;
      this.bestLen = Infinity;
      this.greedyLen = this.tourLength(this.nearestNeighbourTour());
    }

    buildTour() {
      const start = this.rng.int(this.nCities);
      const tour = [start];
      const unvisited = new Set(Array.from({ length: this.nCities }, (_, i) => i));
      unvisited.delete(start);
      let cur = start;
      while (unvisited.size) {
        const cand = [...unvisited];
        const w = cand.map((c) => {
          const eta = 1 / Math.max(this.dist[cur][c], 1e-9);
          return Math.pow(this.tau[cur][c], this.alpha) * Math.pow(eta, this.beta);
        });
        const total = w.reduce((s, v) => s + v, 0);
        let r = this.rng() * total, pick = cand[cand.length - 1];
        for (let i = 0; i < cand.length; i++) { r -= w[i]; if (r <= 0) { pick = cand[i]; break; } }
        tour.push(pick); unvisited.delete(pick); cur = pick;
      }
      return tour;
    }

    step() {
      const tours = [];
      for (let a = 0; a < this.nAnts; a++) {
        const t = this.buildTour();
        const len = this.tourLength(t);
        tours.push({ t, len });
        if (len < this.bestLen) { this.bestLen = len; this.bestTour = t.slice(); }
      }
      // Evaporate first, then every ant deposits Q/L on the edges it used.
      for (let i = 0; i < this.nCities; i++)
        for (let j = 0; j < this.nCities; j++) this.tau[i][j] *= 1 - this.rho;
      for (const { t, len } of tours) {
        const dep = this.Q / len;
        for (let i = 0; i < t.length; i++) {
          const a = t[i], b = t[(i + 1) % t.length];
          this.tau[a][b] += dep; this.tau[b][a] += dep;
        }
      }
      this.iter++;
      this.history.push({
        gen: this.iter,
        best: this.bestLen,
        mean: mean(tours.map((x) => x.len)),
        greedy: this.greedyLen,
      });
      return this.history[this.history.length - 1];
    }
  }

  /* ---------- 6. The VANET beacon world --------------------------------- */
  /* One row = one vehicle's beacon-behaviour summary over a short window,
     already standardised (benign traffic ~ N(0,1) on every feature). An attack
     shifts a signature subset of features. `cost` is the runtime price of
     computing the feature on an on-board unit (1 = cheap counter, 3 = expensive
     cross-checked / plausibility feature).                                  */

  const FEATURES = [
    { name: 'speed_dev',           cost: 1 },  // 0
    { name: 'pos_jump',            cost: 1 },  // 1
    { name: 'accel_incons',        cost: 1 },  // 2
    { name: 'beacon_interval_dev', cost: 1 },  // 3
    { name: 'msg_freq',            cost: 1 },  // 4
    { name: 'rssi_var',            cost: 2 },  // 5
    { name: 'tx_power_dev',        cost: 2 },  // 6
    { name: 'duplicate_id_rate',   cost: 2 },  // 7
    { name: 'neighbour_count',     cost: 1 },  // 8
    { name: 'packet_drop',         cost: 2 },  // 9
    { name: 'hop_count',           cost: 1 },  // 10
    { name: 'latency_var',         cost: 2 },  // 11
    { name: 'route_change',        cost: 2 },  // 12
    { name: 'direction_dev',       cost: 1 },  // 13
    { name: 'trust_history',       cost: 3 },  // 14
    { name: 'plausibility_err',    cost: 3 },  // 15
    { name: 'clock_skew',          cost: 2 },  // 16
    { name: 'noise_a',             cost: 1 },  // 17  pure noise (decoy)
    { name: 'noise_b',             cost: 1 },  // 18  pure noise (decoy)
    { name: 'speed_dev_dup',       cost: 1 },  // 19  redundant copy of feature 0
  ];
  const NFEAT = FEATURES.length;
  const MAXCOST = FEATURES.reduce((s, f) => s + f.cost, 0);

  // Attack signatures: [featureIndex, magnitude]; negative = the feature drops.
  const ATTACKS = [
    { name: 'DoS flooding',         sig: [[4, 3.2], [9, 2.5], [11, 2.0], [3, 1.6]] },
    { name: 'Sybil (fake IDs)',     sig: [[7, 3.0], [8, 2.2], [5, 1.8], [6, 1.5]] },
    { name: 'False data injection', sig: [[1, 3.0], [15, 2.8], [0, 2.4], [2, 2.0]] },
    { name: 'Blackhole routing',    sig: [[12, 2.6], [9, 2.8], [10, 1.8], [14, -2.5]] },
  ];

  // Features an attacker can deliberately damp to look benign.
  const CONTROLLABLE = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15];

  function randomAttacker(rng, stealth) {
    const s = stealth == null ? 0 : stealth;
    return {
      type: rng.int(ATTACKS.length),
      // suppression[k] in [0,1] damps CONTROLLABLE[k]; 0 = naive/loud attacker.
      suppression: CONTROLLABLE.map(() => clamp(s * rng(), 0, 1)),
      fit: 0, evasion: 0, utility: 0,
    };
  }

  function suppressionFor(att, featIdx) {
    const k = CONTROLLABLE.indexOf(featIdx);
    return k < 0 ? 0 : att.suppression[k];
  }

  // Damage the attack still does after hiding its own symptoms. Suppressing a
  // symptom means throttling the attack itself, so a perfectly stealthy attacker
  // is a useless attacker. This tension is what stops the arms race collapsing
  // into "the attacker simply behaves normally".
  function utility(att) {
    const sig = ATTACKS[att.type].sig;
    let num = 0, den = 0;
    for (const [f, m] of sig) {
      const w = Math.abs(m);
      num += w * (1 - suppressionFor(att, f));
      den += w;
    }
    return num / den;
  }

  function benignRow(rng) {
    const x = new Float64Array(NFEAT);
    for (let j = 0; j < NFEAT; j++) x[j] = rng.normal();
    x[14] = 0.6 + 0.7 * rng.normal();          // benign vehicles carry good trust
    x[19] = 0.9 * x[0] + 0.44 * rng.normal();  // redundant-with-noise copy of speed_dev
    return x;
  }

  function attackRow(rng, att) {
    const x = new Float64Array(NFEAT);
    for (let j = 0; j < NFEAT; j++) x[j] = rng.normal();
    x[14] = 0.6 + 0.7 * rng.normal();
    for (const [f, m] of ATTACKS[att.type].sig) {
      x[f] += m * (1 - suppressionFor(att, f));
    }
    x[19] = 0.9 * x[0] + 0.44 * rng.normal();
    return x;
  }

  // Labelled batch: benign rows + rows emitted by the given attacker population
  // (each attacker contributes `perAttacker` rows).
  function makeBatch(rng, attackers, nBenign, perAttacker) {
    const X = [], y = [], src = [];
    for (let i = 0; i < nBenign; i++) { X.push(benignRow(rng)); y.push(0); src.push(-1); }
    attackers.forEach((att, ai) => {
      for (let i = 0; i < perAttacker; i++) { X.push(attackRow(rng, att)); y.push(1); src.push(ai); }
    });
    return { X, y, src };
  }

  /* ---------- 7. GP detectors ------------------------------------------- */
  /* A detector is a symbolic expression tree. It fires ("attack") when
     score(x) > 0, so the evolved constants also encode the threshold.        */

  const OPS = ['+', '-', '*', '/', 'max', 'min'];

  function randomLeaf(rng) {
    return rng() < 0.75
      ? { leaf: 'feat', i: rng.int(NFEAT) }
      : { leaf: 'const', v: Math.round((rng() * 6 - 3) * 100) / 100 };
  }

  // `full` never stops early, `grow` may stop at any level. Mixing the two
  // (ramped half-and-half) is what keeps the initial population from being all
  // stunted single-node rules, which is fatal here: expressing "any one of four
  // attack signatures fired" needs a max-of-max tree several levels deep.
  function randomTree(rng, depth, full) {
    if (depth <= 1 || (!full && rng() < 0.25)) return randomLeaf(rng);
    return {
      op: rng.pick(OPS),
      l: randomTree(rng, depth - 1, full),
      r: randomTree(rng, depth - 1, full),
    };
  }

  function rampedPopulation(rng, size, maxDepth) {
    const pop = [];
    const minDepth = Math.min(3, maxDepth);
    for (let i = 0; i < size; i++) {
      const d = minDepth + (i % Math.max(1, maxDepth - minDepth + 1));
      pop.push(randomTree(rng, d, i % 2 === 0));
    }
    return pop;
  }

  function evalTree(t, x) {
    if (t.leaf === 'feat') return x[t.i];
    if (t.leaf === 'const') return t.v;
    const a = evalTree(t.l, x), b = evalTree(t.r, x);
    switch (t.op) {
      case '+': return a + b;
      case '-': return a - b;
      case '*': return clamp(a * b, -1e6, 1e6);
      case '/': return Math.abs(b) < 1e-6 ? a : clamp(a / b, -1e6, 1e6); // protected division
      case 'max': return Math.max(a, b);
      case 'min': return Math.min(a, b);
      default: return 0;
    }
  }

  function treeSize(t) { return t.leaf ? 1 : 1 + treeSize(t.l) + treeSize(t.r); }

  function treeFeatures(t, set) {
    const s = set || new Set();
    if (t.leaf === 'feat') s.add(t.i);
    else if (!t.leaf) { treeFeatures(t.l, s); treeFeatures(t.r, s); }
    return s;
  }

  function treeCost(t) {
    let c = 0;
    for (const i of treeFeatures(t)) c += FEATURES[i].cost;
    return c;
  }

  function treeToString(t) {
    if (t.leaf === 'feat') return FEATURES[t.i].name;
    if (t.leaf === 'const') return String(t.v);
    if (t.op === 'max' || t.op === 'min') return `${t.op}(${treeToString(t.l)}, ${treeToString(t.r)})`;
    return `(${treeToString(t.l)} ${t.op} ${treeToString(t.r)})`;
  }

  function cloneTree(t) {
    return t.leaf ? { ...t } : { op: t.op, l: cloneTree(t.l), r: cloneTree(t.r) };
  }

  function depthOf(t) { return t.leaf ? 1 : 1 + Math.max(depthOf(t.l), depthOf(t.r)); }

  function collectNodes(t, acc, parent, side) {
    acc.push({ node: t, parent, side });
    if (!t.leaf) { collectNodes(t.l, acc, t, 'l'); collectNodes(t.r, acc, t, 'r'); }
    return acc;
  }

  function subtreeCrossover(rng, a, b, maxDepth) {
    const child = cloneTree(a);
    const nodesA = collectNodes(child, [], null, null);
    const nodesB = collectNodes(b, [], null, null);
    const pa = nodesA[rng.int(nodesA.length)];
    const donor = cloneTree(nodesB[rng.int(nodesB.length)].node);
    if (!pa.parent) return depthOf(donor) <= maxDepth ? donor : child;
    pa.parent[pa.side] = donor;
    return depthOf(child) <= maxDepth ? child : cloneTree(a);
  }

  function mutateTree(rng, t, maxDepth) {
    const child = cloneTree(t);
    const nodes = collectNodes(child, [], null, null);
    const target = nodes[rng.int(nodes.length)];
    const roll = rng();
    let repl;
    if (roll < 0.25 && target.node.leaf === 'const') {
      repl = { leaf: 'const', v: Math.round((target.node.v + rng.normal()) * 100) / 100 };
    } else if (roll < 0.5 && target.node.leaf === 'feat') {
      repl = { leaf: 'feat', i: rng.int(NFEAT) };
    } else {
      repl = randomTree(rng, 2 + rng.int(3), false);
    }
    if (!target.parent) return depthOf(repl) <= maxDepth ? repl : child;
    target.parent[target.side] = repl;
    return depthOf(child) <= maxDepth ? child : cloneTree(t);
  }

  // Confusion matrix + F1 for any predicate detector on a batch.
  function scoreDetector(predictFn, batch) {
    let tp = 0, fp = 0, tn = 0, fn = 0;
    for (let i = 0; i < batch.X.length; i++) {
      const p = predictFn(batch.X[i]) ? 1 : 0;
      const y = batch.y[i];
      if (p === 1 && y === 1) tp++;
      else if (p === 1 && y === 0) fp++;
      else if (p === 0 && y === 0) tn++;
      else fn++;
    }
    const prec = tp + fp ? tp / (tp + fp) : 0;
    const rec = tp + fn ? tp / (tp + fn) : 0;
    const f1 = prec + rec ? (2 * prec * rec) / (prec + rec) : 0;
    const acc = (tp + tn) / Math.max(1, batch.X.length);
    const fpr = fp + tn ? fp / (fp + tn) : 0;
    // MCC, not F1, drives selection: with ~36% attacks in a batch, a rule that
    // flags EVERY vehicle already scores F1 = 0.53, so F1 pays degenerate
    // single-leaf detectors. MCC scores that same rule exactly 0.
    const den = Math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn));
    const mcc = den > 0 ? (tp * tn - fp * fn) / den : 0;
    return { tp, fp, tn, fn, precision: prec, recall: rec, f1, accuracy: acc, fpr, mcc };
  }

  function evalGP(tree, batch) {
    return scoreDetector((x) => evalTree(tree, x) > 0, batch);
  }

  // Detector fitness: detection quality, priced for on-board feature cost and
  // penalised for bloat, so an unreadable 200-node rule cannot win on F1 alone.
  function detectorFitness(tree, batch, lambda, gamma) {
    const m = evalGP(tree, batch);
    const cost = treeCost(tree) / MAXCOST;
    const size = treeSize(tree);
    return { fit: m.mcc - lambda * cost - gamma * size, m, cost, size };
  }

  /* ---------- 8. Adversarial co-evolution ------------------------------- */

  class CoEvolution {
    constructor(opts) {
      const o = opts || {};
      this.detPop = o.detPop || 80;
      this.attPop = o.attPop || 24;
      this.maxDepth = o.maxDepth || 6;
      this.lambda = o.lambda == null ? 0.25 : o.lambda;   // feature-cost price
      this.gamma = o.gamma == null ? 0.002 : o.gamma;     // bloat penalty
      this.tournamentK = o.tournamentK || 4;
      this.elitism = o.elitism == null ? 2 : o.elitism;
      this.nBenign = o.nBenign || 260;
      this.perAttacker = o.perAttacker || 6;
      this.adaptive = o.adaptive !== false;  // false => attackers frozen (static baseline)
      this.attMutation = o.attMutation == null ? 0.25 : o.attMutation;
      this.wEvade = o.wEvade == null ? 0.6 : o.wEvade;    // attacker objective mix
      this.rng = makeRng(o.seed || 2026);
      this.reset();
    }

    reset() {
      this.gen = 0;
      this.history = [];
      this.detectors = rampedPopulation(this.rng, this.detPop, this.maxDepth);
      this.attackers = [];
      for (let i = 0; i < this.attPop; i++) this.attackers.push(randomAttacker(this.rng, 0.15));
      this.hallOfFame = [];   // rolling window of recent elites: opponents for the attackers
      this.archive = [];      // long-term archive of champions: candidates for the final rule
      this.best = null;
    }

    // One co-evolutionary generation:
    //   a) the attacker population emits a fresh labelled batch,
    //   b) detectors are scored on that batch and bred,
    //   c) attackers are scored against the elite detectors and bred.
    step() {
      const batch = makeBatch(this.rng, this.attackers, this.nBenign, this.perAttacker);

      const scored = this.detectors.map((t) => {
        const s = detectorFitness(t, batch, this.lambda, this.gamma);
        return { tree: t, ...s };
      });
      scored.sort((a, b) => b.fit - a.fit);
      this.best = scored[0];
      this.hallOfFame.push(cloneTree(scored[0].tree));
      if (this.hallOfFame.length > 5) this.hallOfFame.shift();
      if (this.gen % 5 === 0 || this.archive.length === 0) {
        this.archive.push(cloneTree(scored[0].tree));
        if (this.archive.length > 30) this.archive.shift();
      }

      const pickDet = () => {
        let best = null;
        for (let i = 0; i < this.tournamentK; i++) {
          const c = scored[this.rng.int(scored.length)];
          if (!best || c.fit > best.fit) best = c;
        }
        return best.tree;
      };
      const nextDet = scored.slice(0, this.elitism).map((s) => cloneTree(s.tree));
      while (nextDet.length < this.detPop) {
        let child = this.rng() < 0.85
          ? subtreeCrossover(this.rng, pickDet(), pickDet(), this.maxDepth)
          : cloneTree(pickDet());
        if (this.rng() < 0.3) child = mutateTree(this.rng, child, this.maxDepth);
        nextDet.push(child);
      }

      // Attackers are graded against the recent elite detectors (hall of fame),
      // which keeps the arms race from cycling against one lucky opponent.
      const elites = this.hallOfFame.slice(-3);
      let attStats;
      if (this.adaptive) {
        for (const att of this.attackers) {
          const probe = makeBatch(this.rng, [att], 0, 12);
          let detected = 0, total = 0;
          for (const e of elites) {
            for (const x of probe.X) { total++; if (evalTree(e, x) > 0) detected++; }
          }
          const detRate = total ? detected / total : 0;
          att.evasion = 1 - detRate;
          att.utility = utility(att);
          att.fit = this.wEvade * att.evasion + (1 - this.wEvade) * att.utility;
        }
        this.attackers.sort((a, b) => b.fit - a.fit);
        attStats = {
          evasion: mean(this.attackers.map((a) => a.evasion)),
          utility: mean(this.attackers.map((a) => a.utility)),
        };
        const pickAtt = () => {
          let best = null;
          for (let i = 0; i < 3; i++) {
            const c = this.attackers[this.rng.int(this.attackers.length)];
            if (!best || c.fit > best.fit) best = c;
          }
          return best;
        };
        const nextAtt = this.attackers.slice(0, 2).map((a) => ({
          type: a.type, suppression: a.suppression.slice(),
          fit: a.fit, evasion: a.evasion, utility: a.utility,
        }));
        while (nextAtt.length < this.attPop) {
          const p1 = pickAtt(), p2 = pickAtt();
          const sup = p1.suppression.map((v, k) => {
            const a = this.rng();                    // blend crossover
            let g = a * v + (1 - a) * p2.suppression[k];
            if (this.rng() < this.attMutation) g += this.rng.normal() * 0.18;
            return clamp(g, 0, 1);
          });
          const type = this.rng() < 0.1
            ? this.rng.int(ATTACKS.length)
            : (this.rng() < 0.5 ? p1.type : p2.type);
          nextAtt.push({ type, suppression: sup, fit: 0, evasion: 0, utility: 0 });
        }
        this.attackers = nextAtt;
      } else {
        for (const att of this.attackers) { att.evasion = 0; att.utility = utility(att); }
        attStats = { evasion: 0, utility: mean(this.attackers.map((a) => a.utility)) };
      }

      this.detectors = nextDet;
      this.gen++;
      const rec = {
        gen: this.gen,
        f1: this.best.m.f1,
        fit: this.best.fit,
        recall: this.best.m.recall,
        fpr: this.best.m.fpr,
        cost: treeCost(this.best.tree),
        size: this.best.size,
        evasion: attStats.evasion,
        utility: attStats.utility,
        meanF1: mean(scored.map((s) => s.m.f1)),
      };
      this.history.push(rec);
      return rec;
    }

    bestRule() {
      return {
        tree: this.best.tree,
        text: treeToString(this.best.tree),
        features: [...treeFeatures(this.best.tree)].map((i) => FEATURES[i].name),
        cost: treeCost(this.best.tree),
        size: treeSize(this.best.tree),
        metrics: this.best.m,
      };
    }
  }

  /* ---------- 9. Baselines ---------------------------------------------- */

  // Gaussian Naive Bayes over ALL features: the "use everything, tune nothing"
  // control. The evolved rule must beat it on cost, and it is expected to
  // degrade once the attackers adapt.
  function trainGNB(batch) {
    const stats = [[], []];
    for (const c of [0, 1]) {
      const rows = batch.X.filter((_, i) => batch.y[i] === c);
      for (let j = 0; j < NFEAT; j++) {
        const col = rows.map((r) => r[j]);
        const m = mean(col);
        const v = Math.max(mean(col.map((x) => (x - m) * (x - m))), 1e-3);
        stats[c][j] = { m, v };
      }
    }
    const n = batch.y.length;
    const prior = [
      batch.y.filter((v) => v === 0).length / n,
      batch.y.filter((v) => v === 1).length / n,
    ];
    return function predict(x) {
      let best = -Infinity, arg = 0;
      for (const c of [0, 1]) {
        let lp = Math.log(Math.max(prior[c], 1e-9));
        for (let j = 0; j < NFEAT; j++) {
          const { m, v } = stats[c][j];
          lp += -0.5 * Math.log(2 * Math.PI * v) - ((x[j] - m) * (x[j] - m)) / (2 * v);
        }
        if (lp > best) { best = lp; arg = c; }
      }
      return arg === 1;
    };
  }

  /* Full experiment behind the app's "Run full experiment" button and behind the
     headless runner that produces the numbers quoted in the report.

     Three detectors, evaluated on the SAME two held-out test sets (naive
     attackers, and the adaptive attackers that survived co-evolution):
       - GNB over all 20 features, trained on naive attackers
       - GP evolved against naive attackers only, then frozen   (static GP)
       - GP co-evolved against adapting attackers               (proposed)
  */
  // The best-of-final-generation is noisy: every generation is scored on a fresh
  // resampled batch. Pick the champion out of the hall of fame on an independent
  // validation batch drawn from the run's own attacker population instead.
  function pickChampion(run, rng) {
    const val = makeBatch(rng, run.attackers, 300, 6);
    let best = null;
    for (const tree of run.archive) {
      const s = detectorFitness(tree, val, run.lambda, run.gamma);
      if (!best || s.fit > best.fit) best = { tree, ...s };
    }
    return best.tree;
  }

  function runExperiment(opts) {
    const o = opts || {};
    const gens = o.gens || 120;
    const seed = o.seed || 2026;
    const rng = makeRng(seed + 999);

    const co = new CoEvolution({ ...o, seed, adaptive: true });
    for (let g = 0; g < gens; g++) co.step();

    const staticRun = new CoEvolution({ ...o, seed: seed + 1, adaptive: false });
    for (let g = 0; g < gens; g++) staticRun.step();

    const naive = Array.from({ length: 24 }, () => randomAttacker(rng, 0.15));
    const gnb = trainGNB(makeBatch(rng, naive, 260, 6));

    const testNaive = makeBatch(rng, naive, 300, 6);
    const testAdaptive = makeBatch(rng, co.attackers, 300, 6);

    const coTree = pickChampion(co, rng);
    const stTree = pickChampion(staticRun, rng);
    return {
      generations: gens,
      seed,
      coevolved: {
        rule: treeToString(coTree),
        features: [...treeFeatures(coTree)].map((i) => FEATURES[i].name),
        cost: treeCost(coTree), size: treeSize(coTree),
        naive: evalGP(coTree, testNaive),
        adaptive: evalGP(coTree, testAdaptive),
      },
      staticGP: {
        rule: treeToString(stTree),
        features: [...treeFeatures(stTree)].map((i) => FEATURES[i].name),
        cost: treeCost(stTree), size: treeSize(stTree),
        naive: evalGP(stTree, testNaive),
        adaptive: evalGP(stTree, testAdaptive),
      },
      gnbAll: {
        rule: 'Gaussian Naive Bayes over all 20 features',
        features: FEATURES.map((f) => f.name),
        cost: MAXCOST, size: NFEAT,
        naive: scoreDetector(gnb, testNaive),
        adaptive: scoreDetector(gnb, testAdaptive),
      },
      history: co.history,
      staticHistory: staticRun.history,
      finalAttackers: co.attackers.map((a) => ({
        type: ATTACKS[a.type].name,
        utility: utility(a),
        suppression: a.suppression.map((v) => Math.round(v * 100) / 100),
      })),
    };
  }

  /* ==========================================================================
   * 10. THE SAME PROBLEM, SOLVED FIVE WAYS
   *
   * Everything above evolves ONE detector family (GP trees). To compare search
   * methods honestly, every family must search for a detector for the SAME
   * problem, be scored by the SAME fitness, and face the SAME adapting
   * attackers. Only the representation and the search operators change.
   *
   *   GA  : real-coded weight vector          w·x + b > 0
   *   PSO : same vector, moved by velocity    w·x + b > 0
   *   ABC : same vector, bee foraging         w·x + b > 0
   *   ACO : feature subset built step by step, weights fitted from the batch
   *   GP  : expression tree                   s(x) > 0
   *
   * A detector, whatever produced it, is:
   *   { predict(x) -> bool, text, features[], cost, size }
   * ==========================================================================*/

  const WEPS = 0.05;          // a weight below this counts as "feature not read"
  const NGENE = NFEAT + 1;    // 20 weights + 1 bias

  function vecUsed(g) {
    const used = [];
    for (let j = 0; j < NFEAT; j++) if (Math.abs(g[j]) > WEPS) used.push(j);
    return used;
  }
  function vecCost(g) {
    let c = 0;
    for (const j of vecUsed(g)) c += FEATURES[j].cost;
    return c;
  }
  function vecText(g) {
    const parts = vecUsed(g).map(
      (j) => `${g[j] >= 0 ? '+' : '-'}${Math.abs(g[j]).toFixed(2)}*${FEATURES[j].name}`);
    if (!parts.length) return 'alarm never fires (no features read)';
    const b = g[NFEAT];
    return `${parts.join(' ')} ${b >= 0 ? '+' : '-'} ${Math.abs(b).toFixed(2)}  >  0`;
  }
  function vecDetector(g) {
    const gg = Float64Array.from(g);
    const used = vecUsed(gg);
    return {
      predict: (x) => {
        let s = gg[NFEAT];
        for (const j of used) s += gg[j] * x[j];
        return s > 0;
      },
      genome: gg,
      text: vecText(gg),
      features: used.map((j) => FEATURES[j].name),
      cost: vecCost(gg),
      size: used.length,
    };
  }

  // One fitness function for every family. `size` is nodes for GP and
  // features-read for the vector families: both are priced for being unreadable.
  function scoreDetectorFull(det, batch, lambda, gamma) {
    const m = scoreDetector(det.predict, batch);
    const fit = m.mcc - lambda * (det.cost / MAXCOST) - gamma * det.size;
    return { det, m, fit, cost: det.cost, size: det.size };
  }

  function randomGenome(rng) {
    const g = new Float64Array(NGENE);
    for (let j = 0; j < NFEAT; j++) g[j] = rng.normal() * 0.6;
    g[NFEAT] = rng.normal() * 0.5;
    return g;
  }

  /* ---------- 10a. GA family (real-coded weights) ------------------------ */

  class GAFamily {
    constructor(o, rng) {
      this.rng = rng;
      this.popSize = o.detPop || 80;
      this.k = o.tournamentK || 4;
      this.elitism = o.elitism == null ? 2 : o.elitism;
      this.cx = 0.9; this.mut = 0.2; this.sigma = 0.3;
      this.ind = Array.from({ length: this.popSize }, () => randomGenome(rng));
    }
    label() { return 'GA (real-coded weights)'; }
    evolve(batch, lambda, gamma) {
      const rng = this.rng;
      const scored = this.ind.map((g) => {
        const s = scoreDetectorFull(vecDetector(g), batch, lambda, gamma);
        s.genome = g;
        return s;
      });
      scored.sort((a, b) => b.fit - a.fit);
      const pick = () => {
        let best = null;
        for (let i = 0; i < this.k; i++) {
          const c = scored[rng.int(scored.length)];
          if (!best || c.fit > best.fit) best = c;
        }
        return best.genome;
      };
      const next = scored.slice(0, this.elitism).map((s) => Float64Array.from(s.genome));
      while (next.length < this.popSize) {
        const p1 = pick(), p2 = pick();
        const child = new Float64Array(NGENE);
        for (let j = 0; j < NGENE; j++) {
          const a = rng();
          child[j] = rng() < this.cx ? a * p1[j] + (1 - a) * p2[j] : p1[j];   // blend crossover
          if (rng() < this.mut) child[j] += rng.normal() * this.sigma;        // Gaussian mutation
          child[j] = clamp(child[j], -6, 6);
        }
        next.push(child);
      }
      this.ind = next;
      return { best: scored[0], meanF1: mean(scored.map((s) => s.m.f1)) };
    }
  }

  /* ---------- 10b. PSO family -------------------------------------------- */

  class PSOFamily {
    constructor(o, rng) {
      this.rng = rng;
      this.n = Math.max(12, Math.round((o.detPop || 80) / 2));
      this.w = 0.72; this.c1 = 1.5; this.c2 = 1.5; this.vmax = 0.8;
      this.particles = Array.from({ length: this.n }, () => {
        const x = randomGenome(rng);
        const v = new Float64Array(NGENE);
        for (let j = 0; j < NGENE; j++) v[j] = (rng() * 2 - 1) * 0.3;
        return { x, v, px: Float64Array.from(x), pfit: -Infinity };
      });
      this.g = Float64Array.from(this.particles[0].x);
      this.gfit = -Infinity;
    }
    label() { return 'PSO (velocity on weights)'; }
    evolve(batch, lambda, gamma) {
      const rng = this.rng;
      const scored = [];
      for (const p of this.particles) {
        const s = scoreDetectorFull(vecDetector(p.x), batch, lambda, gamma);
        scored.push(s);
        if (s.fit > p.pfit) { p.pfit = s.fit; p.px = Float64Array.from(p.x); }
        if (s.fit > this.gfit) { this.gfit = s.fit; this.g = Float64Array.from(p.x); }
      }
      for (const p of this.particles) {
        for (let j = 0; j < NGENE; j++) {
          const r1 = rng(), r2 = rng();
          // v = w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x)
          p.v[j] = this.w * p.v[j] + this.c1 * r1 * (p.px[j] - p.x[j]) + this.c2 * r2 * (this.g[j] - p.x[j]);
          p.v[j] = clamp(p.v[j], -this.vmax, this.vmax);
          p.x[j] = clamp(p.x[j] + p.v[j], -6, 6);
        }
      }
      scored.sort((a, b) => b.fit - a.fit);
      // gbest was scored on an older batch; re-score it here so the reported
      // champion is always measured on the batch it is being compared on.
      const gnow = scoreDetectorFull(vecDetector(this.g), batch, lambda, gamma);
      const best = gnow.fit > scored[0].fit ? gnow : scored[0];
      return { best, meanF1: mean(scored.map((s) => s.m.f1)) };
    }
  }

  /* ---------- 10c. ABC family (artificial bee colony) --------------------- */
  /* Employed bees improve their own food source; onlookers pile onto the good
     sources; a source nobody can improve for `limit` tries is abandoned and a
     scout replaces it with a random one. The scout step is ABC's built-in cure
     for premature convergence — immigration under another name.             */

  class ABCFamily {
    constructor(o, rng) {
      this.rng = rng;
      this.n = Math.max(10, Math.round((o.detPop || 80) / 4));  // food sources
      this.limit = o.abcLimit || 20;
      this.sources = Array.from({ length: this.n }, () => ({ x: randomGenome(rng), trials: 0 }));
    }
    label() { return 'ABC (bee colony)'; }
    neighbour(x, partner) {
      const rng = this.rng;
      const y = Float64Array.from(x);
      const j = rng.int(NGENE);
      const phi = rng() * 2 - 1;
      y[j] = clamp(x[j] + phi * (x[j] - partner[j]), -6, 6);
      return y;
    }
    evolve(batch, lambda, gamma) {
      const rng = this.rng;
      const score = (x) => scoreDetectorFull(vecDetector(x), batch, lambda, gamma);
      for (const s of this.sources) s.scored = score(s.x);

      for (let i = 0; i < this.n; i++) {                    // employed bees
        const s = this.sources[i];
        let k = rng.int(this.n); if (k === i) k = (k + 1) % this.n;
        const cand = this.neighbour(s.x, this.sources[k].x);
        const cs = score(cand);
        if (cs.fit > s.scored.fit) { s.x = cand; s.scored = cs; s.trials = 0; } else s.trials++;
      }
      const ranked = this.sources.slice().sort((a, b) => b.scored.fit - a.scored.fit);
      for (let o = 0; o < this.n; o++) {                    // onlooker bees
        const idx = Math.min(this.n - 1, Math.floor(Math.abs(rng.normal()) * this.n * 0.4));
        const s = ranked[idx];
        const k = rng.int(this.n);
        const cand = this.neighbour(s.x, this.sources[k].x);
        const cs = score(cand);
        if (cs.fit > s.scored.fit) { s.x = cand; s.scored = cs; s.trials = 0; } else s.trials++;
      }
      for (const s of this.sources) {                       // scout bees
        if (s.trials > this.limit) { s.x = randomGenome(rng); s.scored = score(s.x); s.trials = 0; }
      }
      const all = this.sources.map((s) => s.scored).sort((a, b) => b.fit - a.fit);
      return { best: all[0], meanF1: mean(all.map((s) => s.m.f1)) };
    }
  }

  /* ---------- 10d. ACO family (feature-trail construction) ---------------- */
  /* ACO cannot fly a point through weight space — it BUILDS a solution one
     choice at a time. So here an ant builds the detector: it adds features one
     by one along a pheromone trail, then the weights for that subset are fitted
     from the batch (difference of class means) and the threshold is scanned.
     Pheromone rewards features that showed up in good detectors; evaporation
     lets the colony forget an early lucky guess.                            */

  class ACOFamily {
    constructor(o, rng) {
      this.rng = rng;
      this.nAnts = Math.max(10, Math.round((o.detPop || 80) / 4));
      this.alpha = 1.0;                            // weight of pheromone
      this.beta = 2.0;                             // weight of the greedy hint
      this.rho = o.acoRho == null ? 0.15 : o.acoRho;  // evaporation
      this.maxFeat = 6;
      this.tau = new Array(NFEAT).fill(1);
    }
    label() { return 'ACO (feature-trail construction)'; }

    // Greedy hint: how well a feature separates the classes, per unit of cost.
    heuristic(batch) {
      const eta = new Array(NFEAT).fill(0);
      const w = new Array(NFEAT).fill(0);
      for (let j = 0; j < NFEAT; j++) {
        let sa = 0, na = 0, sb = 0, nb = 0;
        for (let i = 0; i < batch.X.length; i++) {
          if (batch.y[i] === 1) { sa += batch.X[i][j]; na++; } else { sb += batch.X[i][j]; nb++; }
        }
        const d = (na ? sa / na : 0) - (nb ? sb / nb : 0);
        w[j] = d;
        eta[j] = Math.abs(d) / FEATURES[j].cost + 1e-6;
      }
      return { eta, w };
    }

    buildDetector(batch, eta, w) {
      const rng = this.rng;
      const chosen = [];
      const avail = new Set(Array.from({ length: NFEAT }, (_, i) => i));
      const nWanted = 2 + rng.int(this.maxFeat - 1);
      while (chosen.length < nWanted && avail.size) {
        const cand = [...avail];
        const p = cand.map((j) => Math.pow(this.tau[j], this.alpha) * Math.pow(eta[j], this.beta));
        const tot = p.reduce((s, v) => s + v, 0);
        let r = rng() * tot, take = cand[cand.length - 1];
        for (let i = 0; i < cand.length; i++) { r -= p[i]; if (r <= 0) { take = cand[i]; break; } }
        chosen.push(take); avail.delete(take);
      }
      // The ant chooses WHICH features; the data chooses how to weigh them.
      const g = new Float64Array(NGENE);
      for (const j of chosen) g[j] = w[j];
      let bestB = 0, bestMcc = -Infinity;
      for (let t = -4; t <= 4; t += 0.25) {
        g[NFEAT] = -t;
        const m = scoreDetector(vecDetector(g).predict, batch);
        if (m.mcc > bestMcc) { bestMcc = m.mcc; bestB = -t; }
      }
      g[NFEAT] = bestB;
      return { g, chosen };
    }

    evolve(batch, lambda, gamma) {
      const { eta, w } = this.heuristic(batch);
      const ants = [];
      for (let a = 0; a < this.nAnts; a++) {
        const { g, chosen } = this.buildDetector(batch, eta, w);
        const s = scoreDetectorFull(vecDetector(g), batch, lambda, gamma);
        s.chosen = chosen;
        ants.push(s);
      }
      ants.sort((a, b) => b.fit - a.fit);
      for (let j = 0; j < NFEAT; j++) this.tau[j] *= 1 - this.rho;        // evaporate
      for (const s of ants) {                                             // deposit
        const dep = Math.max(0, s.fit);
        for (const j of s.chosen) this.tau[j] += dep;
      }
      for (let j = 0; j < NFEAT; j++) this.tau[j] = clamp(this.tau[j], 0.05, 20);
      return { best: ants[0], meanF1: mean(ants.map((s) => s.m.f1)) };
    }
  }

  /* ---------- 10e. GP family (wraps the tree code above) ------------------ */

  class GPFamily {
    constructor(o, rng) {
      this.rng = rng;
      this.popSize = o.detPop || 80;
      this.maxDepth = o.maxDepth || 6;
      this.k = o.tournamentK || 4;
      this.elitism = o.elitism == null ? 2 : o.elitism;
      this.trees = rampedPopulation(rng, this.popSize, this.maxDepth);
    }
    label() { return 'GP (evolved formula)'; }
    evolve(batch, lambda, gamma) {
      const rng = this.rng;
      const scored = this.trees.map((tree) => {
        const s = detectorFitness(tree, batch, lambda, gamma);
        return {
          fit: s.fit, m: s.m, cost: treeCost(tree), size: s.size, tree,
          det: {
            predict: (x) => evalTree(tree, x) > 0,
            text: treeToString(tree),
            features: [...treeFeatures(tree)].map((i) => FEATURES[i].name),
            cost: treeCost(tree), size: s.size, tree,
          },
        };
      });
      scored.sort((a, b) => b.fit - a.fit);
      const pick = () => {
        let best = null;
        for (let i = 0; i < this.k; i++) {
          const c = scored[rng.int(scored.length)];
          if (!best || c.fit > best.fit) best = c;
        }
        return best.tree;
      };
      const next = scored.slice(0, this.elitism).map((s) => cloneTree(s.tree));
      while (next.length < this.popSize) {
        let child = rng() < 0.85 ? subtreeCrossover(rng, pick(), pick(), this.maxDepth) : cloneTree(pick());
        if (rng() < 0.3) child = mutateTree(rng, child, this.maxDepth);
        next.push(child);
      }
      this.trees = next;
      return { best: scored[0], meanF1: mean(scored.map((s) => s.m.f1)) };
    }
  }

  const FAMILIES = {
    ga:  { name: 'GA',  make: (o, rng) => new GAFamily(o, rng),
           blurb: 'Evolution over a weight vector: parents blend, children mutate, the fittest breed.' },
    pso: { name: 'PSO', make: (o, rng) => new PSOFamily(o, rng),
           blurb: 'A flock of weight vectors, each pulled toward its own best spot and the swarm best.' },
    abc: { name: 'ABC', make: (o, rng) => new ABCFamily(o, rng),
           blurb: 'Bees improve food sources; exhausted sources are abandoned and scouts start fresh.' },
    aco: { name: 'ACO', make: (o, rng) => new ACOFamily(o, rng),
           blurb: 'Ants build the detector one feature at a time along a pheromone trail.' },
    gp:  { name: 'GP',  make: (o, rng) => new GPFamily(o, rng),
           blurb: 'Evolution over expression trees: the answer is a readable formula, not a weight list.' },
  };

  /* ---------- 10f. One arms race, any family ----------------------------- */

  class CoEvo {
    constructor(opts) {
      const o = opts || {};
      this.familyKey = o.family || 'gp';
      this.lambda = o.lambda == null ? 0.25 : o.lambda;
      this.gamma = o.gamma == null ? 0.002 : o.gamma;
      this.attPop = o.attPop || 24;
      this.nBenign = o.nBenign || 260;
      this.perAttacker = o.perAttacker || 6;
      this.adaptive = o.adaptive !== false;
      this.attMutation = o.attMutation == null ? 0.25 : o.attMutation;
      this.wEvade = o.wEvade == null ? 0.6 : o.wEvade;
      this.opts = o;
      this.rng = makeRng(o.seed || 2026);
      this.reset();
    }
    reset() {
      this.gen = 0;
      this.history = [];
      this.family = FAMILIES[this.familyKey].make(this.opts, this.rng);
      this.attackers = Array.from({ length: this.attPop }, () => randomAttacker(this.rng, 0.15));
      this.hallOfFame = [];
      this.archive = [];
      this.best = null;
    }
    step() {
      const batch = makeBatch(this.rng, this.attackers, this.nBenign, this.perAttacker);
      const { best, meanF1 } = this.family.evolve(batch, this.lambda, this.gamma);
      this.best = best;

      this.hallOfFame.push(best.det);
      if (this.hallOfFame.length > 5) this.hallOfFame.shift();
      if (this.gen % 5 === 0 || this.archive.length === 0) {
        this.archive.push(best.det);
        if (this.archive.length > 30) this.archive.shift();
      }

      const elites = this.hallOfFame.slice(-3);
      let attStats;
      if (this.adaptive) {
        for (const att of this.attackers) {
          const probe = makeBatch(this.rng, [att], 0, 12);
          let detected = 0, total = 0;
          for (const e of elites) for (const x of probe.X) { total++; if (e.predict(x)) detected++; }
          att.evasion = 1 - (total ? detected / total : 0);
          att.utility = utility(att);
          att.fit = this.wEvade * att.evasion + (1 - this.wEvade) * att.utility;
        }
        this.attackers.sort((a, b) => b.fit - a.fit);
        attStats = {
          evasion: mean(this.attackers.map((a) => a.evasion)),
          utility: mean(this.attackers.map((a) => a.utility)),
        };
        const pickAtt = () => {
          let top = null;
          for (let i = 0; i < 3; i++) {
            const c = this.attackers[this.rng.int(this.attackers.length)];
            if (!top || c.fit > top.fit) top = c;
          }
          return top;
        };
        const nextAtt = this.attackers.slice(0, 2).map((a) => ({
          type: a.type, suppression: a.suppression.slice(),
          fit: a.fit, evasion: a.evasion, utility: a.utility,
        }));
        while (nextAtt.length < this.attPop) {
          const p1 = pickAtt(), p2 = pickAtt();
          const sup = p1.suppression.map((v, k) => {
            const a = this.rng();
            let g = a * v + (1 - a) * p2.suppression[k];
            if (this.rng() < this.attMutation) g += this.rng.normal() * 0.18;
            return clamp(g, 0, 1);
          });
          const type = this.rng() < 0.1 ? this.rng.int(ATTACKS.length)
                                        : (this.rng() < 0.5 ? p1.type : p2.type);
          nextAtt.push({ type, suppression: sup, fit: 0, evasion: 0, utility: 0 });
        }
        this.attackers = nextAtt;
      } else {
        for (const att of this.attackers) { att.evasion = 0; att.utility = utility(att); }
        attStats = { evasion: 0, utility: mean(this.attackers.map((a) => a.utility)) };
      }

      this.gen++;
      const rec = {
        gen: this.gen, f1: best.m.f1, fit: best.fit, mcc: best.m.mcc,
        recall: best.m.recall, fpr: best.m.fpr, cost: best.cost, size: best.size,
        evasion: attStats.evasion, utility: attStats.utility, meanF1,
      };
      this.history.push(rec);
      return rec;
    }
    bestDetector() { return this.best ? this.best.det : null; }
    // The last generation is noisy (fresh batch each time), so the champion is
    // picked out of the archive on an independent validation batch.
    champion(rng) {
      const val = makeBatch(rng, this.attackers, 300, 6);
      let best = null;
      for (const det of this.archive) {
        const s = scoreDetectorFull(det, val, this.lambda, this.gamma);
        if (!best || s.fit > best.fit) best = s;
      }
      return best.det;
    }
  }

  /* ---------- 10g. The comparison experiment ----------------------------- */
  /* Every family co-evolves against adapting attackers, and separately against
     frozen ones. All champions — plus the do-nothing GNB control — are then
     scored on the SAME two held-out test sets, so the comparison is fair.    */

  function runComparison(opts) {
    const o = opts || {};
    const gens = o.gens || 100;
    const seed = o.seed || 2026;
    const keys = o.families || ['ga', 'pso', 'abc', 'aco', 'gp'];
    const rng = makeRng(seed + 999);

    const runs = [];
    const histories = {};
    keys.forEach((k, i) => {
      const co = new CoEvo({ ...o, family: k, seed: seed + i * 17, adaptive: true });
      for (let g = 0; g < gens; g++) co.step();
      const st = new CoEvo({ ...o, family: k, seed: seed + i * 17 + 1, adaptive: false });
      for (let g = 0; g < gens; g++) st.step();
      histories[k] = { coevolved: co.history, frozen: st.history };
      runs.push({ key: k, co, st });
    });

    // The adaptive test set: pool the survivors of every family's arms race, so
    // no family is tested only against the attackers it personally trained on.
    const pooled = [];
    for (const { co } of runs) pooled.push(...co.attackers.slice(0, Math.ceil(24 / runs.length)));
    const naive = Array.from({ length: 24 }, () => randomAttacker(rng, 0.15));
    const testNaive = makeBatch(rng, naive, 300, 6);
    const testAdaptive = makeBatch(rng, pooled, 300, 6);

    const results = [];
    for (const { key, co, st } of runs) {
      const champ = co.champion(rng);
      const stChamp = st.champion(rng);
      results.push({
        family: FAMILIES[key].name, key, blurb: FAMILIES[key].blurb,
        coevolved: {
          rule: champ.text, features: champ.features, cost: champ.cost, size: champ.size,
          naive: scoreDetector(champ.predict, testNaive),
          adaptive: scoreDetector(champ.predict, testAdaptive),
        },
        frozen: {
          rule: stChamp.text, features: stChamp.features, cost: stChamp.cost, size: stChamp.size,
          naive: scoreDetector(stChamp.predict, testNaive),
          adaptive: scoreDetector(stChamp.predict, testAdaptive),
        },
      });
    }

    const gnb = trainGNB(makeBatch(rng, naive, 260, 6));
    results.push({
      family: 'GNB', key: 'gnb',
      blurb: 'No search at all: read every feature, fit a textbook classifier. The control.',
      coevolved: null,
      frozen: {
        rule: 'Gaussian Naive Bayes over all 20 features',
        features: FEATURES.map((f) => f.name), cost: MAXCOST, size: NFEAT,
        naive: scoreDetector(gnb, testNaive),
        adaptive: scoreDetector(gnb, testAdaptive),
      },
    });

    return { seed, generations: gens, results, histories };
  }

  const Engine = {
    makeRng, clamp, mean, std,
    FAMILIES, CoEvo, runComparison, vecDetector, vecText, vecCost, scoreDetectorFull,
    LANDSCAPES, GALab, PSOLab, ACOLab,
    FEATURES, NFEAT, MAXCOST, ATTACKS, CONTROLLABLE,
    randomAttacker, utility, benignRow, attackRow, makeBatch,
    randomTree, rampedPopulation, evalTree, treeSize, treeCost, treeFeatures, treeToString,
    detectorFitness, evalGP, scoreDetector, trainGNB,
    CoEvolution, pickChampion, runExperiment,
  };

  if (typeof module !== 'undefined' && module.exports) module.exports = Engine;
  root.Engine = Engine;
})(typeof globalThis !== 'undefined' ? globalThis : this);
