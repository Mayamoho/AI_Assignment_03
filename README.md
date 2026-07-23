# AI Lab 3 — Population-Based / Swarm Intelligence

Lab 3 covers the **nature-inspired / population-based** pillar (GA, GP, PSO, ACO,
swarm intelligence). The Q-learning / value-iteration material in
`lab4_Instruction.pdf` is **Lab 4** and is not part of this deliverable.

The five steps the task PDF asks for, all done:

1. **Understanding** — what class of problems these methods solve (app → *Understanding* tab; report → Introduction + Lit-review §Assignment 3).
2. **Literature scan** — basic tier vs exceptional tier (app → *Literature* tab; report → §Assignment 3 lit review).
3. **Overall understanding** — the three functional roles (direct optimiser / artifact generator / outer-loop tuner).
4. **Problem established** — adversarially co-evolved GP intrusion-detection rules for VANETs (app → *Our problem* tab; report → §Assignment 3 Problem Formulation).
5. **Implementation** — live, runnable, reproducible (app → *Solution* tab; report → Methodology + Results).

## Contents

| Path | What it is |
|------|-----------|
| `webapp/index.html` | Interactive app — open directly in any browser, no server needed |
| `webapp/engine.js`  | All algorithms. Teaching labs (GA/PSO/ACO) **and** five detector families (GA, PSO, ABC, ACO, GP) that each solve the VANET problem, plus the co-evolution driver and the GNB control. Runs in browser **and** Node |
| `scripts/run_comparison.mjs` | **Head-to-head runner** — all five methods + control, 5 seeds |
| `scripts/run_experiments.mjs` | The earlier GP-vs-baseline runner (deeper study of our own method) |
| `results/comparison.json` | Five-method comparison output (5 seeds × 120 generations) |
| `results/results.json` | GP-vs-baseline output (8 seeds × 120 generations) |
| `Task3_Complete_Guide.pdf` | The task, every step and the results — in plain language |
| `App_Guide_and_Demo.pdf` | Every tab and button explained, plus a step-by-step demo script for the viva |
| `AI_Lab_report_template/main.tex` | The report — Lab 3 pillar written in full |
| `AI_Lab_report_template/references.bib` | 33 references (duplicates from the original template removed) |

## Run the app

Open `webapp/index.html` in a browser. Everything runs client-side.

## Reproduce the report numbers

```bash
node scripts/run_experiments.mjs 2026 7 13 42 101 314 271 999
```

Same `engine.js` as the app; a given seed reproduces a given run bit-for-bit in
Node and in the browser alike.

## Build the report

Needs a LaTeX install (TeX Live). Not present on this machine — install with
`sudo apt-get install texlive-latex-extra texlive-science` (or use Overleaf),
then:

```bash
cd AI_Lab_report_template
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Static checks already pass: all 31 citation keys resolve, no duplicate bib keys,
braces and environments balanced. Before submitting, fill in `\title`/`\author`,
the two earlier-lab placeholders (Assignments 1–2), and cross-check the reference
list against the instructor's shared master list.

## The headline result

The same problem is solved by **five** search methods (GA, PSO, ABC, ACO, GP) plus
a no-search control (GNB), under the same fitness and the same adapting attackers.
Three findings, from `node scripts/run_comparison.mjs 2026 7 13 42 101`:

1. **The vector methods never learn to economise.** GA, PSO and ABC all search the
   same 21-number weight vector and all end up reading 16–18 of the 20 features —
   PSO's champion even keeps both planted noise decoys and the redundant copy. They
   pay nearly the full cost of the all-features baseline and still score worse than it.
2. **Only the constructive methods are cheap.** ACO (builds a feature trail) and GP
   (builds a formula) land at ~6 cost units instead of 31 — about 1/5 of the on-board
   computation — at similar MCC. GP's rule is the only human-readable one.
3. **Co-evolution helps everyone except GP** (+0.02 GA, +0.04 PSO, +0.06 ABC,
   +0.02 ACO, **−0.04 GP**). That negative result about our own method stays in the report.

Overall: for raw accuracy, don't use a metaheuristic — the plain classifier wins, but
it collapses hardest under adversarial drift (−0.28 F1). Population-based search earns
its place when the detector must be cheap, readable and robust — and it is the
**representation**, not the animal in the algorithm's name, that delivers that.
# AI_Assignment_03
# AI_Assignment_03
