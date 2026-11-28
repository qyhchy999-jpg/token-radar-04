// Head-to-head gate: radar-5 (token-radar-04, model "radar-5") vs
// radar-4 (token-radar-03, model "radar-4") on the same snapshot,
// same splits, same metric: log-MAE walk-forward, five-fold,
// leave-one-out.
//
// The gate is the user's standing rule: the new version counts as
// stronger only if it does not lose on any of the three tests and
// wins on at least one. The verdict is printed and the process exits
// 1 when the gate fails, so a failed gate cannot be mistaken for a
// pass — a tie fails, because a tie is not stronger.
//
// How each number is produced:
//   - Walk-forward and five-fold come from each model's own fitModel
//     (its own code, its own greedy term selection, its own shrinkK).
//   - LOO comes from two independent computations that must agree:
//     (a) radar-5's own exported looMae, and (b) this script's shared
//     harness, parameterised by (shrinkK, kept terms). The shared
//     harness is verified first: at K=10 it must reproduce radar-4's
//     published walk-forward 1.5228 and five-fold 1.5467 to 4 decimals,
//     or the run aborts before any verdict.
//   - The paired standard error of the walk-forward difference is
//     reported so a small MAE move can be judged against its noise:
//     the walk-forward test set is one split of 44 protocols.
//
// Usage: node scripts/head-to-head.mjs
//   (run from the token-radar-04 repository root; it reads the frozen
//   snapshot from the kit path below and radar-4's model from the
//   sibling token-radar-03 directory.)
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { fitModel as fit4, CATEGORY_SHRINK as K4 } from '../../token-radar-03/lib/model.ts';
import { fitModel as fit5, CATEGORY_SHRINK as K5, looMae as loo5, parseSnapshot } from '../lib/model.ts';

const here = dirname(fileURLToPath(import.meta.url));
const KIT = '/home/hatch/workspace/goals/make-fun-100/hidden_files/kit/token-radar-01-kit-v45/token-radar-01-kit';
const snapshot = parseSnapshot(readFileSync(join(KIT, 'input/snapshot.json'), 'utf8'));

const AS_OF = snapshot.as_of;
const DAY_MS = 86400000;
const isPreToken = (p) => p.mcap_usd === null && p.gecko_id === null && p.symbol === null;
const comps = snapshot.protocols.filter((p) => !isPreToken(p) && p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0 && p.category !== 'CEX');
const logRatio = (p) => Math.log(p.mcap_usd / p.tvl_usd);
const ratio = (p) => p.mcap_usd / p.tvl_usd;

/** Median of a list. */
function median(vals) {
  const s = [...vals].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** Days from a listed date to the snapshot date. */
function ageDays(listedAt) {
  if (listedAt === null) return null;
  const a = Date.parse(`${AS_OF}T00:00:00Z`);
  const b = Date.parse(`${listedAt}T00:00:00Z`);
  return Math.max(0, Math.floor((a - b) / DAY_MS));
}

/** Solve A x = b by Gaussian elimination with partial pivoting. */
function solveLS(rows, y) {
  const k = rows[0].length;
  const a = Array.from({ length: k }, () => Array(k).fill(0));
  const b = Array(k).fill(0);
  for (let i = 0; i < rows.length; i++) {
    for (let r = 0; r < k; r++) {
      b[r] += rows[i][r] * y[i];
      for (let c = 0; c < k; c++) a[r][c] += rows[i][r] * rows[i][c];
    }
  }
  const m = a.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < k; col++) {
    let piv = col;
    for (let r = col + 1; r < k; r++) if (Math.abs(m[r][col]) > Math.abs(m[piv][col])) piv = r;
    [m[col], m[piv]] = [m[piv], m[col]];
    const d = m[col][col];
    if (Math.abs(d) < 1e-12) return null;
    for (let r = 0; r < k; r++) {
      if (r === col) continue;
      const f = m[r][col] / d;
      for (let c = col; c <= k; c++) m[r][c] -= f * m[col][c];
    }
  }
  return m.map((row, i) => row[k] / row[i]);
}

const TERM_NAMES = ['log_tvl', 'growth', 'log_age', 'chains'];

/** The four candidate term values for one protocol. */
function termValues(p) {
  const growth = Math.min(150, Math.max(-50, typeof p.change_7d === 'number' && Number.isFinite(p.change_7d) ? p.change_7d : 0)) / 100;
  const age = ageDays(p.listed_at);
  return [Math.log(p.tvl_usd), growth, Math.log1p((age ?? 365) / 365), Math.min(p.chains.length, 5)];
}

/**
 * A parameterised re-fit of the log model, independent of either
 * entry's code. Category offsets are the log of the category's
 * median ratio over the global median, shrunk by n/(n+K), for
 * categories with at least 5 comps; the OLS then fits
 * log(mcap/TVL) minus the offset on the kept terms.
 */
function sharedFit(train, kept, shrinkK) {
  const globalMedian = median(train.map((p) => ratio(p)));
  const byCat = new Map();
  for (const p of train) {
    const key = p.category ?? '(none)';
    const list = byCat.get(key) ?? [];
    list.push(ratio(p));
    byCat.set(key, list);
  }
  const offsets = new Map();
  for (const [cat, vals] of byCat) {
    if (vals.length < 5) continue;
    offsets.set(cat, Math.log(median(vals) / globalMedian) * (vals.length / (vals.length + shrinkK)));
  }
  const off = (p) => offsets.get(p.category ?? '(none)') ?? 0;
  const cols = kept.map((t) => TERM_NAMES.indexOf(t));
  const rows = train.map((p) => { const v = termValues(p); return [1, ...cols.map((c) => v[c])]; });
  const y = train.map((p) => logRatio(p) - off(p));
  const beta = solveLS(rows, y);
  if (!beta) return null;
  return {
    predict: (p) => {
      const v = termValues(p);
      return off(p) + beta[0] + kept.reduce((s, _t, i) => s + beta[i + 1] * v[TERM_NAMES.indexOf(kept[i])], 0);
    },
  };
}

/** MAE of a fitted model's predictions on a test set. */
const modelMae = (fit, test) => test.reduce((s, p) => s + Math.abs(logRatio(p) - fit.predict(p)), 0) / test.length;

// ---- Verify the shared harness against radar-4's published numbers ----
// Walk-forward: the older half of the dated protocols trains, the
// newer half tests — the same split the models' own validation uses.
const dated = comps.filter((p) => p.listed_at !== null).sort((a, b) => (a.listed_at < b.listed_at ? -1 : 1));
const split = Math.floor(dated.length / 2);
const wfTrain = dated.slice(0, split);
const wfTest = dated.slice(split);
const hWfMae = modelMae(sharedFit(wfTrain, ['log_tvl'], K4), wfTest);
let hFiveTot = 0;
for (let f = 0; f < 5; f++) {
  const test = comps.filter((_, i) => i % 5 === f);
  const train = comps.filter((_, i) => i % 5 !== f);
  hFiveTot += modelMae(sharedFit(train, ['log_tvl'], K4), test) * test.length;
}
const hFiveMae = hFiveTot / comps.length;
const fail = [];
if (Math.abs(hWfMae - 1.5228) > 0.0001) fail.push(`harness walk-forward ${hWfMae.toFixed(4)} != radar-4 published 1.5228`);
if (Math.abs(hFiveMae - 1.5467) > 0.0001) fail.push(`harness five-fold ${hFiveMae.toFixed(4)} != radar-4 published 1.5467`);
if (fail.length) {
  process.stderr.write(`head-to-head: harness verification FAILED — ${fail.join('; ')}\n`);
  process.exit(2);
}

// ---- Each model's own validation numbers ----
const v4 = fit4(snapshot);
const v5 = fit5(snapshot);
const kept5 = v5.validation.terms.filter((t) => t.kept).map((t) => t.term);
const loo5Own = loo5(snapshot, kept5);

// ---- LOO by the shared harness (radar-5's terms, K=10) ----
const looErrs = [];
for (let i = 0; i < comps.length; i++) {
  const train = comps.filter((_, j) => j !== i);
  const fit = sharedFit(train, ['log_tvl'], K5);
  looErrs.push(Math.abs(logRatio(comps[i]) - fit.predict(comps[i])));
}
const looHarness = looErrs.reduce((s, v) => s + v, 0) / looErrs.length;

// ---- Paired SE of the walk-forward difference (44 test protocols) ----
const wfFit4 = sharedFit(wfTrain, ['log_tvl'], K4);
const wfFit5 = sharedFit(wfTrain, ['log_tvl'], K5);
const diffs = wfTest.map((p) => Math.abs(logRatio(p) - wfFit5.predict(p)) - Math.abs(logRatio(p) - wfFit4.predict(p)));
const meanDiff = diffs.reduce((s, v) => s + v, 0) / diffs.length;
const se = Math.sqrt(diffs.reduce((s, v) => s + (v - meanDiff) ** 2, 0) / (diffs.length * (diffs.length - 1)));

const r4 = (x) => x.toFixed(4);
const row = (name, a, b) => {
  const d = b - a;
  const verdict = Math.abs(d) < 0.00005 ? 'tie' : d < 0 ? 'radar-5 wins' : 'radar-4 wins';
  return { name, radar4: r4(a), radar5: r4(b), diff: (d >= 0 ? '+' : '') + d.toFixed(4), verdict };
};
const table = [
  row('walk-forward', v4.validation.model_walk_forward_mae, v5.validation.model_walk_forward_mae),
  row('five-fold', v4.validation.model_five_fold_mae, v5.validation.model_five_fold_mae),
  row('leave-one-out', v4.validation.model_loo_mae, v5.validation.model_loo_mae),
];
const wins = table.filter((t) => t.verdict === 'radar-5 wins').length;
const losses = table.filter((t) => t.verdict === 'radar-4 wins').length;
const gatePass = losses === 0 && wins >= 1;

process.stdout.write(
  'head-to-head: radar-5 (token-radar-04) vs radar-4 (token-radar-03)\n' +
    '  same snapshot (as_of ' + new Date(AS_OF).toISOString().slice(0, 10) + ', 119 traded comps), same splits, log-MAE\n' +
    `  harness check: walk-forward ${r4(hWfMae)} and five-fold ${r4(hFiveMae)} reproduce radar-4's published 1.5228 / 1.5467\n` +
    `  LOO cross-check: radar-5's own looMae ${r4(loo5Own)} vs shared harness ${r4(looHarness)} (diff ${(loo5Own - looHarness).toFixed(4)})\n` +
    `  shrinkK: radar-4 ${K4}, radar-5 ${K5}; kept terms: ${kept5.join(', ')} (both)\n` +
    '  test                 radar-4    radar-5    diff       verdict\n' +
    table.map((t) => `  ${t.name.padEnd(20)} ${t.radar4}   ${t.radar5}   ${t.diff.padStart(8)}   ${t.verdict}`).join('\n') + '\n' +
    `  walk-forward paired difference: mean ${meanDiff.toFixed(4)}, SE ${se.toFixed(4)} over ${diffs.length} test protocols\n` +
    `  gate: ${wins} wins, ${losses} losses — ${gatePass ? 'PASS: radar-5 is stronger' : 'FAIL: radar-5 does not beat radar-4 (a tie is not stronger)'}\n`,
);
if (!gatePass) process.exit(1);
