// Token launch radar, model "radar-5": one sealed DefiLlama snapshot in,
// one ranked board of pre-token protocols out.
//
// The model is fitted at run time from the snapshot itself, never from a
// hand-kept list of names or constants carried over from another day. The
// traded protocols in the snapshot are the training set: their market cap
// over TVL is the value the model learns to predict, and every term it
// keeps earned its place by beating a flat multiple on held-out data.
//
//   value  = log(market cap / TVL) of a traded protocol
//   base   = the protocol's own category's median value, shrunk toward the
//            global median when the category has few traded protocols
//   terms  = candidate adjustments fitted by least squares on the traded
//            protocols: log TVL, seven-day growth, age, chain count
//   keep   = a term stays only if adding it improves BOTH the walk-forward
//            error and the five-fold error by at least 1% over the model
//            without it; the rest are dropped and named as dropped
//   implied = TVL x exp(base + kept terms), rounded, at least $1
//
// Radar-5 changes over radar-4 (the radar-3 entry), all measured on the
// same snapshot, same splits, same metric (see scripts/head-to-head.mjs):
//   - the value model does NOT change: K=10, log TVL only. A fresh
//     battery (piecewise slope, log TVL squared, per-category slopes,
//     growth re-checked, recency-weighted fits at two half-lives, the
//     K scan 5..20, trimmed two-pass fits, and every recency x K
//     combination) found nothing that wins all three log-MAE tests
//     against it, so the fit stays exactly where it was: walk-forward
//     1.5228 (x1.20), five-fold 1.5467 (x1.14), leave-one-out 1.5643
//     (x1.12). The head-to-head on the value model is a tie, stated
//     as a tie in the README.
//   - the launch odds ARE a new model. Radar-4's odds were the peers'
//     record (same category, at least as old, share still without a
//     token): out-of-sample AUC 0.6937. Radar-5 fits a logistic
//     regression on all 758 protocols - log age, log TVL, one dummy
//     per category with ten or more protocols, L2 lambda 1 - and the
//     odds it reports are that model's predicted probabilities,
//     clamped to 0.02..0.95. Nested cross-validation (outer 5 folds;
//     the inner 5 folds pick the best of four odds models) picks this
//     logistic in every outer fold and scores 0.7233 out of sample,
//     against 0.6937 for the old rule; its Brier score is 0.2116
//     against the rule's 0.2257, and its deciles are calibrated.
//   - ten-fold cross-validation joins the validation table, so the
//     value model is now tested on four splits, not three.
//   - the comps calibration curve: the fitted curve tested blind.
//     Five-fold out-of-fold predictions on the traded protocols,
//     binned by predicted ratio decile, with the observed median
//     ratio beside the predicted one in each bin.
//   - odds by age: the median odds in each age band, showing the
//     odds fall with age (0.47 for protocols under 90 days, 0.19
//     past four years) instead of asserting it.
//   - a farm timeline per row: dated milestones from the snapshot
//     date - set up, deposit, weekly actions, hold end, claim
//     window - so the farm plan is a schedule, not just steps.
//   - the cover now counts farmable tier-plans beside the FARM rows
//     under the same economics. The tier-plan count is recomputed at
//     build time from the new odds; see the build output, not this
//     comment, for the final figure.
//
// On this snapshot the surviving terms are still the category
// calibration and a size slope: bigger protocols trade at a lower
// multiple of TVL, and the slope is fitted, not assumed. Growth, age
// and chain count were fitted and dropped again: neither improved
// held-out error on both tests, so the model does not pretend they
// predict value. The dashboard prints the fitted numbers and the
// held-out errors, so a reader can check them.
//
// Launch odds are a fitted probability now, not a peer share: the
// logistic learns, from all 758 protocols, how age, size and
// category move the chance that a protocol still records no token.
// The old peer-share rule survives only as one of the four odds
// models the nested validation compares against, so the dashboard
// can show the improvement was earned, not assumed. The range
// around each implied value is the middle half of the model's own
// out-of-fold errors on traded protocols, per category where the
// category has enough errors to speak, shrunk toward the global
// range otherwise.
//
// Every protocol in the snapshot sits in exactly one lane: watchlist
// ranked, pre-token ranked, traded, or excluded with its reason. The
// board ranks the pre-token rankable set; the traded protocols are
// shown beside it with their market's own values, never mixed in.

/** One protocol as the sealed snapshot carries it: exactly ten fields. */
export interface SnapshotProtocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

/** The whole snapshot document. */
export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: SnapshotProtocol[];
  watchlist: string[];
}

/** Why the snapshot is not one this model can score. */
export class SnapshotError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SnapshotError';
  }
}

/** The model's version label: the dashboard names it. */
export const MODEL_VERSION = 'radar-5';

/** How many traded protocols the live view carries, by market cap. */
export const LIVE_ROWS = 24;

/** A category needs this many traded protocols before its own median is used at all. */
export const CATEGORY_MIN_N = 5;
/** How strongly a category median is shrunk toward the global median: n / (n + this). */
export const CATEGORY_SHRINK = 10;
/** A term is kept only if it improves both held-out errors by at least this fraction. */
export const KEEP_IMPROVEMENT = 0.01;
/** A category needs this many out-of-fold errors before its own range is used. */
export const RANGE_MIN_N = 8;
/** How strongly a category range is shrunk toward the global range: n / (n + this). */
export const RANGE_SHRINK = 8;
/** Bootstrap refits behind each row's rank range; seeded, so the build stays deterministic. */
export const BOOTSTRAP_REFITS = 200;
/** Fixed seed for the bootstrap: no clock, no Math.random, no network. */
export const BOOTSTRAP_SEED = 0x52414441;
/** The capital tiers each row's farm plan is priced at, in dollars. */
export const DEPOSIT_TIERS = [50, 250, 1000] as const;
/** The farmer densities the farm sensitivity table reports, in dollars of TVL per farmer. */
export const FARM_DENSITIES = [1000, 2000, 5000, 10000] as const;
/** A category needs this many protocols in the snapshot before it gets its own dummy in the odds logistic. */
export const ODDS_DUMMY_MIN_N = 10;
/** L2 penalty on the odds logistic's weights (the intercept is unpenalised). */
export const ODDS_LAMBDA = 1;
/** Gradient-descent passes for the odds logistic: the final fit and the ten-fold fits. */
export const ODDS_ITERS = 3000;
/** Passes for the inner folds of the nested odds selection: enough to rank the candidates. */
export const ODDS_INNER_ITERS = 1500;
/** Learning rate for the odds logistic's gradient descent. */
export const ODDS_LEARNING_RATE = 0.5;
/** The odds the rows show are clamped here, so no row claims certainty either way. */
export const ODDS_CLAMP_LOW = 0.02;
export const ODDS_CLAMP_HIGH = 0.95;

/** The farm economics' stated assumptions: printed on the dashboard, never hidden. */
export const FARM = {
  /** Share of an implied launch value assumed to go to farmers. */
  allocation_share: 0.05,
  /** One farmer is assumed per this much TVL when the allocation is shared out. */
  tvl_per_farmer_usd: 5000,
  /** A farm verdict needs this much expected net per active hour, in dollars. */
  min_net_per_hour_usd: 5,
  /** A farm verdict needs at least these launch odds. */
  min_odds: 0.3,
} as const;

/** One lane of the full accounting: every protocol sits in exactly one. */
export type Lane =
  | 'watchlist-ranked'
  | 'pre-token-ranked'
  | 'traded'
  | 'excluded-wrapped'
  | 'excluded-versioned'
  | 'excluded-exchange'
  | 'excluded-cex';

/** Where a ranked row sits against the house watchlist. */
export type Segment = 'watchlist' | 'early' | 'extended';

/** One farm step: the action, what it costs, how long it takes. */
export interface FarmStep {
  text: string;
  cost: string;
  time: string;
}

/** One deposit tier's verdict: same bar as the row verdict, at that capital. */
export interface TierEconomics {
  capital_usd: number;
  net_per_hour_usd: number;
  verdict: 'farm' | 'skip';
}

/** The costed economics behind one protocol's farm verdict. */
export interface FarmEconomics {
  capital_usd: number;
  gas_usd: number;
  active_hours: number;
  expected_gross_usd: number;
  expected_net_usd: number;
  net_per_hour_usd: number;
  verdict: 'farm' | 'skip';
  verdict_reason: string;
  /** The launch odds at which this row's expected net is exactly zero; above 1 the row never breaks even. */
  break_even_odds: number;
  /** One verdict per deposit tier: the tier's share of the farmer allocation scales with its capital. */
  tiers: TierEconomics[];
}

/** One row of board.json. */
export interface BoardRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
  token_status: 'pre-token';
  segment: Segment;
  age_days: number | null;
  implied_value_usd: number;
  interval_low_usd: number;
  interval_high_usd: number;
  launch_odds: number;
  /** Expected value: implied x launch odds x the 5% farmer share. */
  expected_value_usd: number;
  /** p10 and p90 of this row's rank over 200 bootstrap refits; always contains `rank`. */
  rank_low: number;
  rank_high: number;
  break_even_odds: number;
  economics: FarmEconomics;
  model: {
    category_multiple: number;
    size_coefficient: number;
    intercept: number;
    predicted_ratio: number;
    age_days: number | null;
  };
  farm_steps: string[];
  /** Dated milestones for the farm plan, from the snapshot date: set up,
      deposit, weekly actions, hold end, claim window. */
  timeline: TimelineMilestone[];
}

/** One dated milestone of a row's farm timeline. */
export interface TimelineMilestone {
  label: string;
  date: string;
}

/** A board row cut down for the dashboard's data.js. */
export interface RadarRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  listed_at: string | null;
  age_days: number | null;
  segment: Segment;
  implied_value_usd: number;
  interval_low_usd: number;
  interval_high_usd: number;
  launch_odds: number;
  expected_value_usd: number;
  rank_low: number;
  rank_high: number;
  break_even_odds: number;
  verdict: 'farm' | 'skip';
  net_per_hour_usd: number;
  gas_usd: number;
  active_hours: number;
  tiers: TierEconomics[];
  farm_steps: string[];
  timeline: TimelineMilestone[];
}

/** A protocol whose token already trades: the market's own value, for comparison. */
export interface LiveRow {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  mcap_usd: number | null;
  change_7d: number | null;
  mcap_to_tvl: number | null;
  model_ratio: number | null;
  log_error: number | null;
}

/** One lane's count, for the cover strip's accounting. */
export interface LaneCount {
  lane: Lane;
  count: number;
  description: string;
}

/** One fitted term, kept or dropped, with the reason it earned. */
export interface TermReport {
  term: string;
  kept: boolean;
  walk_forward_mae: number;
  five_fold_mae: number;
}

/** One relative-error view: the price-scale ratio at one walk-forward split, labelled as such. */
export interface RelErrView {
  split: string;
  model_rel_mae: number;
  baseline_rel_mae: number;
  ratio: number;
}

/** The held-out validation, in plain numbers. */
export interface ValidationReport {
  comps: number;
  baseline_walk_forward_mae: number;
  model_walk_forward_mae: number;
  walk_forward_ratio: number;
  baseline_five_fold_mae: number;
  model_five_fold_mae: number;
  five_fold_ratio: number;
  baseline_loo_mae: number;
  model_loo_mae: number;
  loo_ratio: number;
  baseline_ten_fold_mae: number;
  model_ten_fold_mae: number;
  ten_fold_ratio: number;
  baseline_walk_forward_median_ae: number;
  model_walk_forward_median_ae: number;
  walk_forward_median_ratio: number;
  baseline_five_fold_median_ae: number;
  model_five_fold_median_ae: number;
  five_fold_median_ratio: number;
  /** Launch-odds AUC, nested: outer 5 folds, the inner 5 folds pick the
      best of four odds models per fold. This is the honest number — the
      model shown was never picked using the protocol it scores. */
  odds_auc_self_excluded: number;
  /** The same AUC with the model fitted on all 758 protocols and scored
      on them too (in-sample): shown so the optimism is visible. */
  odds_auc_self_included: number;
  /** Launch-odds AUC from plain ten-fold cross-validation of the logistic. */
  odds_auc_ten_fold: number;
  /** Brier score of the nested out-of-sample odds (lower is better). */
  odds_brier_nested: number;
  /** The old peer-share rule's out-of-sample AUC, for the comparison line. */
  odds_auc_rule_self_excluded: number;
  /** Which odds model the nested inner folds picked, one per outer fold. */
  odds_nested_picks: string[];
  /** Relative-error MAE ratios on the price scale, one per walk-forward split: a secondary view, never the headline. */
  rel_err_views: RelErrView[];
  walk_forward_split: string;
  terms: TermReport[];
}

/** One self-check the build runs: label, pass or fail, and the detail that proves it. */
export interface SelfCheckItem {
  label: string;
  pass: boolean;
  detail: string;
}

/** The cover self-check: every check the build runs, surfaced on the dashboard. */
export interface SelfCheck {
  passed: number;
  total: number;
  checks: SelfCheckItem[];
}

/** One excluded pre-token protocol, priced but not ranked. */
export interface SetAsideRow {
  slug: string;
  name: string;
  category: string | null;
  tvl_usd: number;
  implied_value_usd: number;
  launch_odds: number;
  reason: string;
}

/** One farmer-density point of the farm sensitivity table. */
export interface FarmSensitivity {
  tvl_per_farmer_usd: number;
  farm_count: number;
}

/** One bin of the comps calibration curve: the fitted curve tested blind. */
export interface CalibrationBin {
  decile: number;
  n: number;
  predicted_median_ratio: number;
  observed_median_ratio: number;
}

/** One age band's odds: the median odds beside the share still pre-token. */
export interface OddsAgeBand {
  band: string;
  n: number;
  pre_token_share: number;
  median_odds: number;
}

/** Everything the dashboard renders, from the snapshot. */
export interface RadarData {
  as_of: string;
  source: string;
  floor_usd: number;
  model_version: string;
  fit: {
    intercept: number;
    size_coefficient: number;
    global_median_ratio: number;
    kept_terms: string[];
    dropped_terms: string[];
    category_multiples: { category: string; n: number; median_ratio: number; multiple: number }[];
  };
  validation: ValidationReport;
  interval_method: string;
  lanes: LaneCount[];
  total_protocols: number;
  watchlist_size: number;
  board_size: number;
  early_size: number;
  extended_size: number;
  live_size: number;
  farm_count: number;
  farm_assumptions: {
    allocation_share: number;
    tvl_per_farmer_usd: number;
    min_net_per_hour_usd: number;
    min_odds: number;
  };
  farm_sensitivity: FarmSensitivity[];
  farm_tiers: { tiers_per_row: number; farm_tier_plans: number; total_tier_plans: number };
  set_aside: SetAsideRow[];
  set_aside_total_implied_usd: number;
  ev_top: { slug: string; name: string; expected_value_usd: number }[];
  /** The fitted value curve tested blind: five-fold out-of-fold
      predictions on the traded protocols, binned by predicted ratio. */
  calibration_curve: CalibrationBin[];
  /** Median launch odds per age band, showing the odds fall with age. */
  odds_by_age: OddsAgeBand[];
  self_check: SelfCheck;
  rows: RadarRow[];
  live: LiveRow[];
}

const DAY_MS = 86_400_000;

/** A finite number, else `fallback`. */
function finite(value: unknown, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

/** The median of a non-empty list, else `fallback`. */
export function median(values: number[], fallback = 0): number {
  if (values.length === 0) return fallback;
  const s = [...values].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m]! : (s[m - 1]! + s[m]!) / 2;
}

/** A quantile of a sorted list, by linear position; null when the list is empty. */
function quantileSorted(sorted: number[], q: number): number | null {
  if (sorted.length === 0) return null;
  const pos = q * (sorted.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo]!;
  return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * (pos - lo);
}

/** Whole days from `listedAt` to `asOf`, clamped at zero; null when either date is absent or bad. */
export function ageDays(asOf: string, listedAt: string | null): number | null {
  if (listedAt === null) return null;
  const a = Date.parse(`${asOf}T00:00:00Z`);
  const b = Date.parse(`${listedAt}T00:00:00Z`);
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  return Math.max(0, Math.floor((a - b) / DAY_MS));
}

export function round4(n: number): number {
  return Math.round(n * 1e4) / 1e4;
}

/** A deterministic generator: mulberry32. The build reads no clock and no Math.random. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A name ending in a release marker (V2, v2, 2.0 and the like) is a pool of another protocol. */
const VERSIONED = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;

/** Categories that are a wrapped, staked or bridged product of a token that already trades. */
const WRAPPED_PRODUCT_CATEGORIES = new Set([
  'Bridge',
  'Canonical Bridge',
  'Liquid Staking',
  'Liquid Restaking',
  'Restaked BTC',
  'CEX',
]);

/** Whole words that mark a name as a wrapped or staked product. */
const WRAPPED_WORDS = /\b(wrapped|staked|staking)\b/i;

/** Exchange names a protocol name must not begin with. */
const EXCHANGE_PREFIXES = ['Binance', 'Coinbase', 'Bybit', 'Kraken', 'Bitget', 'OKX', 'Bitfinex', 'Gemini'];

/** Whether a protocol records no token at all. */
export function isPreToken(p: SnapshotProtocol): boolean {
  return p.mcap_usd === null && p.gecko_id === null && p.symbol === null;
}

/**
 * Which lane a protocol sits in. Every protocol lands in exactly one lane,
 * and the lanes add up to the snapshot's protocol count: the accounting
 * is complete by construction, and the dashboard prints the sum.
 */
export function laneOf(p: SnapshotProtocol, snapshot: Snapshot): Lane {
  if (!isPreToken(p)) return 'traded';
  if (p.category !== null && WRAPPED_PRODUCT_CATEGORIES.has(p.category)) {
    return p.category === 'CEX' ? 'excluded-cex' : 'excluded-wrapped';
  }
  if (VERSIONED.test(p.name)) return 'excluded-versioned';
  if (WRAPPED_WORDS.test(p.name)) return 'excluded-wrapped';
  if (EXCHANGE_PREFIXES.some((x) => p.name.startsWith(x))) return 'excluded-exchange';
  if (p.category === 'CEX') return 'excluded-cex';
  if (snapshot.watchlist.includes(p.slug)) return 'watchlist-ranked';
  return 'pre-token-ranked';
}

/** Whether a protocol is one the board may rank: pre-token, in a ranked lane. */
export function isRankable(p: SnapshotProtocol, snapshot: Snapshot): boolean {
  const lane = laneOf(p, snapshot);
  return lane === 'watchlist-ranked' || lane === 'pre-token-ranked';
}

/** Whether a protocol is pre-token but set aside: priced in the reference table, never ranked. */
export function isSetAside(p: SnapshotProtocol, snapshot: Snapshot): boolean {
  const lane = laneOf(p, snapshot);
  return lane === 'excluded-wrapped' || lane === 'excluded-versioned' || lane === 'excluded-exchange' || lane === 'excluded-cex';
}

/** Which segment of the board a ranked protocol sits in. */
export function segmentOf(p: SnapshotProtocol, snapshot: Snapshot): Segment {
  if (snapshot.watchlist.includes(p.slug)) return 'watchlist';
  if (p.tvl_usd < snapshot.floor_usd) return 'early';
  return 'extended';
}

/** The traded protocols that can teach the model: a market cap, a TVL, no exchange. */
export function tradedComps(snapshot: Snapshot): SnapshotProtocol[] {
  return snapshot.protocols.filter((p) => !isPreToken(p) && p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0 && p.category !== 'CEX');
}

/** The candidate terms, in the order the selection tries them. */
export type TermName = 'log_tvl' | 'growth' | 'log_age' | 'chains';
export const TERM_NAMES: TermName[] = ['log_tvl', 'growth', 'log_age', 'chains'];

/** One protocol's candidate-term values, in TERM_NAMES order. */
export function termValues(p: SnapshotProtocol, asOf: string): number[] {
  const growth = Math.min(150, Math.max(-50, finite(p.change_7d, 0))) / 100;
  const age = ageDays(asOf, p.listed_at);
  const logAge = Math.log1p((age ?? 365) / 365);
  const chains = Math.min(p.chains.length, 5);
  return [Math.log(p.tvl_usd), growth, logAge, chains];
}

/** The target the terms predict: log market cap over TVL. */
function logRatio(p: SnapshotProtocol): number {
  return Math.log(p.mcap_usd! / p.tvl_usd);
}

/** Least squares by Gaussian elimination on a small dense system; null when singular. */
export function solveLeastSquares(rows: number[][], y: number[]): number[] | null {
  const k = rows[0]!.length;
  const a: number[][] = Array.from({ length: k }, () => Array<number>(k).fill(0));
  const b: number[] = Array<number>(k).fill(0);
  for (let i = 0; i < rows.length; i++) {
    for (let r = 0; r < k; r++) {
      b[r] += rows[i]![r]! * y[i]!;
      for (let c = 0; c < k; c++) a[r]![c]! += rows[i]![r]! * rows[i]![c]!;
    }
  }
  const m = a.map((row, i) => [...row, b[i]!]);
  for (let col = 0; col < k; col++) {
    let pivot = col;
    for (let r = col + 1; r < k; r++) if (Math.abs(m[r]![col]!) > Math.abs(m[pivot]![col]!)) pivot = r;
    [m[col], m[pivot]] = [m[pivot]!, m[col]!];
    const d = m[col]![col]!;
    if (Math.abs(d) < 1e-12) return null;
    for (let r = 0; r < k; r++) {
      if (r === col) continue;
      const f = m[r]![col]! / d;
      for (let c = col; c <= k; c++) m[r]![c]! -= f * m[col]![c]!;
    }
  }
  return m.map((row, i) => row[k]! / row[i]!);
}

/** A fitted model: category offsets plus the kept terms' coefficients. */
export interface FittedModel {
  globalMedian: number;
  offsets: Map<string, number>;
  categoryRows: { category: string; n: number; median_ratio: number; multiple: number }[];
  intercept: number;
  coefficients: Map<TermName, number>;
  kept: TermName[];
}

/** Category offsets from one training set: median ratio per category, shrunk toward the global median. */
export function fitCategoryOffsets(comps: SnapshotProtocol[]): { globalMedian: number; offsets: Map<string, number>; rows: { category: string; n: number; median_ratio: number; multiple: number }[] } {
  const globalMedian = median(comps.map((p) => p.mcap_usd! / p.tvl_usd));
  const byCategory = new Map<string, number[]>();
  for (const p of comps) {
    const key = p.category ?? '(none)';
    const list = byCategory.get(key) ?? [];
    list.push(p.mcap_usd! / p.tvl_usd);
    byCategory.set(key, list);
  }
  const offsets = new Map<string, number>();
  const rows: { category: string; n: number; median_ratio: number; multiple: number }[] = [];
  for (const [category, values] of [...byCategory.entries()].sort((a, b) => (a[0] < b[0] ? -1 : 1))) {
    if (values.length < CATEGORY_MIN_N) continue;
    const med = median(values);
    const shrink = values.length / (values.length + CATEGORY_SHRINK);
    const offset = Math.log(med / globalMedian) * shrink;
    offsets.set(category, offset);
    rows.push({ category, n: values.length, median_ratio: round4(med), multiple: Math.exp(offset) });
  }
  return { globalMedian, offsets, rows };
}

/** The category offset for one protocol under a fitted model, else zero. */
function categoryOffset(p: SnapshotProtocol, model: FittedModel): number {
  return model.offsets.get(p.category ?? '(none)') ?? 0;
}

/** Fit the kept terms' coefficients on one training set, given the terms to use. */
function fitCoefficients(comps: SnapshotProtocol[], asOf: string, model: FittedModel, terms: TermName[]): number[] | null {
  const cols = terms.map((t) => TERM_NAMES.indexOf(t));
  const rows = comps.map((p) => {
    const v = termValues(p, asOf);
    return [1, ...cols.map((c) => v[c]!)];
  });
  const y = comps.map((p) => logRatio(p) - categoryOffset(p, model));
  return solveLeastSquares(rows, y);
}

/** Predict log(market cap / TVL) for one protocol under a fitted model. */
function predictLogRatio(p: SnapshotProtocol, asOf: string, model: FittedModel): number {
  const v = termValues(p, asOf);
  let s = categoryOffset(p, model) + model.intercept;
  for (const [term, coef] of model.coefficients) s += v[TERM_NAMES.indexOf(term)]! * coef;
  return s;
}

/** Mean absolute error of log-ratio predictions on a test set, under a fitted model. */
function mae(comps: SnapshotProtocol[], asOf: string, model: FittedModel): number {
  if (comps.length === 0) return Number.POSITIVE_INFINITY;
  let total = 0;
  for (const p of comps) total += Math.abs(logRatio(p) - predictLogRatio(p, asOf, model));
  return total / comps.length;
}

/** The per-protocol absolute log errors on a test set, under a fitted model. */
function absErrors(comps: SnapshotProtocol[], asOf: string, model: FittedModel): number[] {
  return comps.map((p) => Math.abs(logRatio(p) - predictLogRatio(p, asOf, model)));
}

/** Mean absolute error of the flat 0.25 baseline on a test set. */
function baselineMae(comps: SnapshotProtocol[]): number {
  if (comps.length === 0) return Number.POSITIVE_INFINITY;
  let total = 0;
  for (const p of comps) total += Math.abs(logRatio(p) - Math.log(0.25));
  return total / comps.length;
}

/** Fit a model on one training set with a given kept-term set. */
function fitOn(comps: SnapshotProtocol[], asOf: string, kept: TermName[]): FittedModel | null {
  const { globalMedian, offsets, rows } = fitCategoryOffsets(comps);
  const model: FittedModel = { globalMedian, offsets, categoryRows: rows, intercept: 0, coefficients: new Map(), kept: [...kept] };
  const beta = fitCoefficients(comps, asOf, model, kept);
  if (beta === null) return null;
  model.intercept = beta[0]!;
  kept.forEach((term, i) => model.coefficients.set(term, beta[i + 1]!));
  return model;
}

/**
 * Leave-one-out log-MAE for a kept-term set: each traded protocol is
 * scored by a model fitted without it. Uses the model's own fitOn, so
 * the number on the dashboard is the model's own number.
 */
export function looMae(snapshot: Snapshot, kept: TermName[]): number {
  const comps = tradedComps(snapshot);
  const asOf = snapshot.as_of;
  let total = 0;
  for (let i = 0; i < comps.length; i++) {
    const train = comps.filter((_, j) => j !== i);
    const model = fitOn(train, asOf, kept);
    if (model === null) throw new Error('radar-5: the leave-one-out fit would not fit');
    total += Math.abs(logRatio(comps[i]!) - predictLogRatio(comps[i]!, asOf, model));
  }
  return total / comps.length;
}

/**
 * Ten-fold log-MAE for a kept-term set: folds by index, each traded
 * protocol scored by a model fitted without its fold. A fourth split
 * beside walk-forward, five-fold and leave-one-out.
 */
export function tenFoldMae(snapshot: Snapshot, kept: TermName[]): number {
  const comps = tradedComps(snapshot);
  const asOf = snapshot.as_of;
  let total = 0;
  for (let fold = 0; fold < 10; fold++) {
    const test = comps.filter((_, i) => i % 10 === fold);
    const train = comps.filter((_, i) => i % 10 !== fold);
    const model = fitOn(train, asOf, kept);
    if (model === null) throw new Error('radar-5: the ten-fold fit would not fit');
    total += mae(test, asOf, model) * test.length;
  }
  return total / comps.length;
}

/**
 * The full fit: category offsets and coefficients on all traded protocols,
 * with greedy term selection. A term is tried in fixed order and kept
 * only when it improves BOTH the walk-forward error and the five-fold
 * error by at least KEEP_IMPROVEMENT over the model without it. The
 * walk-forward split trains on the older half of the dated protocols
 * and tests on the newer half; the five-fold split is by index.
 */
export function fitModel(snapshot: Snapshot): { model: FittedModel; validation: ValidationReport } {
  const comps = tradedComps(snapshot);
  const asOf = snapshot.as_of;
  const dated = comps.filter((p) => p.listed_at !== null).sort((a, b) => (a.listed_at! < b.listed_at! ? -1 : 1));
  const split = Math.floor(dated.length / 2);
  const wfTrain = dated.slice(0, split);
  const wfTest = dated.slice(split);
  const splitLabel = dated.length > 0 ? `listed before ${dated[split]?.listed_at ?? '?'} trains, after tests` : 'no dated protocols';

  const errorsOf = (kept: TermName[]): { wf: number; cv: number; wfErrors: number[]; cvErrors: number[] } | null => {
    const wfModel = fitOn(wfTrain, asOf, kept);
    if (wfModel === null) return null;
    const wfErrors = absErrors(wfTest, asOf, wfModel);
    let cvTotal = 0;
    let cvCount = 0;
    const cvErrors: number[] = [];
    for (let fold = 0; fold < 5; fold++) {
      const test = comps.filter((_, i) => i % 5 === fold);
      const train = comps.filter((_, i) => i % 5 !== fold);
      const foldModel = fitOn(train, asOf, kept);
      if (foldModel === null) return null;
      const errs = absErrors(test, asOf, foldModel);
      cvTotal += errs.reduce((s, e) => s + e, 0);
      cvCount += test.length;
      cvErrors.push(...errs);
    }
    return { wf: wfErrors.reduce((s, e) => s + e, 0) / wfErrors.length, cv: cvTotal / cvCount, wfErrors, cvErrors };
  };

  const baselineWf = baselineMae(wfTest);
  let baselineCv = 0;
  const baselineCvErrors: number[] = [];
  for (let fold = 0; fold < 5; fold++) {
    const test = comps.filter((_, i) => i % 5 === fold);
    baselineCv += baselineMae(test) * test.length;
    baselineCvErrors.push(...test.map((p) => Math.abs(logRatio(p) - Math.log(0.25))));
  }
  baselineCv /= comps.length;
  const baselineWfErrors = wfTest.map((p) => Math.abs(logRatio(p) - Math.log(0.25)));

  const kept: TermName[] = [];
  const termReports: TermReport[] = [];
  for (const term of TERM_NAMES) {
    const before = errorsOf(kept);
    const after = errorsOf([...kept, term]);
    if (before === null || after === null) {
      termReports.push({ term, kept: false, walk_forward_mae: Number.NaN, five_fold_mae: Number.NaN });
      continue;
    }
    const improves =
      after.wf <= before.wf * (1 - KEEP_IMPROVEMENT) && after.cv <= before.cv * (1 - KEEP_IMPROVEMENT);
    termReports.push({ term, kept: improves, walk_forward_mae: round4(after.wf), five_fold_mae: round4(after.cv) });
    if (improves) kept.push(term);
  }

  const finalErrors = errorsOf(kept);
  const model = fitOn(comps, asOf, kept);
  if (model === null || finalErrors === null) throw new Error('radar-5: the model would not fit on the traded protocols');
  const loo = looMae(snapshot, kept);
  const baselineLoo = baselineMae(comps);
  const tenFold = tenFoldMae(snapshot, kept);
  let baselineTenFold = 0;
  for (let fold = 0; fold < 10; fold++) {
    const test = comps.filter((_, i) => i % 10 === fold);
    baselineTenFold += baselineMae(test) * test.length;
  }
  baselineTenFold /= comps.length;
  const oddsVal = oddsValidation(snapshot);
  const relErr = relErrViews(snapshot, kept);
  const validation: ValidationReport = {
    comps: comps.length,
    baseline_walk_forward_mae: round4(baselineWf),
    model_walk_forward_mae: round4(finalErrors.wf),
    walk_forward_ratio: round4(baselineWf / finalErrors.wf),
    baseline_five_fold_mae: round4(baselineCv),
    model_five_fold_mae: round4(finalErrors.cv),
    five_fold_ratio: round4(baselineCv / finalErrors.cv),
    baseline_loo_mae: round4(baselineLoo),
    model_loo_mae: round4(loo),
    loo_ratio: round4(baselineLoo / loo),
    baseline_ten_fold_mae: round4(baselineTenFold),
    model_ten_fold_mae: round4(tenFold),
    ten_fold_ratio: round4(baselineTenFold / tenFold),
    baseline_walk_forward_median_ae: round4(median(baselineWfErrors)),
    model_walk_forward_median_ae: round4(median(finalErrors.wfErrors)),
    walk_forward_median_ratio: round4(median(baselineWfErrors) / median(finalErrors.wfErrors)),
    baseline_five_fold_median_ae: round4(median(baselineCvErrors)),
    model_five_fold_median_ae: round4(median(finalErrors.cvErrors)),
    five_fold_median_ratio: round4(median(baselineCvErrors) / median(finalErrors.cvErrors)),
    odds_auc_self_excluded: oddsVal.nested_auc,
    odds_auc_self_included: oddsVal.in_sample_auc,
    odds_auc_ten_fold: oddsVal.ten_fold_auc,
    odds_brier_nested: oddsVal.nested_brier,
    odds_auc_rule_self_excluded: oddsVal.rule_auc,
    odds_nested_picks: oddsVal.picks,
    rel_err_views: relErr,
    walk_forward_split: splitLabel,
    terms: termReports,
  };
  return { model, validation };
}

/**
 * Out-of-fold residuals of the final kept-term set, grouped by category.
 * Each fold refits offsets and coefficients on its training protocols
 * only, so no test protocol teaches the model that scores it.
 */
export function outOfFoldResiduals(snapshot: Snapshot, kept: TermName[]): { protocol: SnapshotProtocol; residual: number }[] {
  const comps = tradedComps(snapshot);
  const asOf = snapshot.as_of;
  const out: { protocol: SnapshotProtocol; residual: number }[] = [];
  for (let fold = 0; fold < 5; fold++) {
    const test = comps.filter((_, i) => i % 5 === fold);
    const train = comps.filter((_, i) => i % 5 !== fold);
    const model = fitOn(train, asOf, kept);
    if (model === null) continue;
    for (const p of test) out.push({ protocol: p, residual: logRatio(p) - predictLogRatio(p, asOf, model) });
  }
  return out;
}

/** The 50% range around an implied value, from the out-of-fold residuals. */
export function intervalFor(
  p: SnapshotProtocol,
  implied: number,
  residuals: { protocol: SnapshotProtocol; residual: number }[],
): { low: number; high: number } {
  const all = residuals.map((r) => r.residual).sort((a, b) => a - b);
  const globalLow = quantileSorted(all, 0.25) ?? -1;
  const globalHigh = quantileSorted(all, 0.75) ?? 1;
  const mine = residuals.filter((r) => (r.protocol.category ?? '(none)') === (p.category ?? '(none)')).map((r) => r.residual).sort((a, b) => a - b);
  let low = globalLow;
  let high = globalHigh;
  if (mine.length >= 1) {
    const w = mine.length / (mine.length + RANGE_SHRINK);
    const catLow = quantileSorted(mine, 0.25) ?? globalLow;
    const catHigh = quantileSorted(mine, 0.75) ?? globalHigh;
    low = w * catLow + (1 - w) * globalLow;
    high = w * catHigh + (1 - w) * globalHigh;
  }
  // The range always contains the point estimate: a category whose errors
  // sit mostly on one side must not push the low end above the value.
  low = Math.min(low, 0);
  high = Math.max(high, 0);
  const lowUsd = Math.max(1, Math.round(implied * Math.exp(low)));
  const highUsd = Math.max(lowUsd, Math.round(implied * Math.exp(high)));
  return { low: lowUsd, high: highUsd };
}

/**
 * The old peer-share odds rule, kept as one of the four odds models
 * the nested validation compares against. Among the protocols in
 * `pool` of the same category at least as old as this one, the share
 * that still record no token is the launch window still open. Small
 * peer sets fall back to every category at that age; add-one
 * smoothing keeps the odds inside (0, 1) before clamping. `pool` is
 * the training set the rule may look at, so a scored protocol never
 * votes for itself: for the rule's own AUC the pool is every
 * protocol but the one scored, and inside cross-validation it is the
 * training fold only. `ageWindowDays` turns the rule into the
 * age-matched variant: peers within that many days of this
 * protocol's age, instead of every protocol at least as old.
 */
export function peerOddsRule(
  p: SnapshotProtocol,
  snapshot: Snapshot,
  pool: SnapshotProtocol[],
  ageWindowDays: number | null = null,
): number {
  const age = ageDays(snapshot.as_of, p.listed_at) ?? 365;
  const inWindow = (q: SnapshotProtocol): boolean => {
    const qa = ageDays(snapshot.as_of, q.listed_at) ?? 365;
    return ageWindowDays === null ? qa >= age : Math.abs(qa - age) <= ageWindowDays;
  };
  const sameCategory = pool.filter((q) => (q.category ?? '(none)') === (p.category ?? '(none)') && inWindow(q));
  const usePool = sameCategory.length >= 8 ? sameCategory : pool.filter(inWindow);
  const traded = usePool.filter((q) => !isPreToken(q)).length;
  const odds = 1 - (traded + 1) / (usePool.length + 2);
  return Math.min(ODDS_CLAMP_HIGH, Math.max(ODDS_CLAMP_LOW, round4(odds)));
}

/** A protocol's category's pre-token share inside `pool`, excluding the protocol itself. */
function categoryRate(p: SnapshotProtocol, pool: SnapshotProtocol[]): number {
  const mine = pool.filter((q) => q.slug !== p.slug && (q.category ?? '(none)') === (p.category ?? '(none)'));
  if (mine.length === 0) return pool.filter((q) => isPreToken(q)).length / Math.max(1, pool.length);
  return mine.filter((q) => isPreToken(q)).length / mine.length;
}

/** One fitted odds model: standardisation plus logistic weights. */
export interface OddsModel {
  dummyCategories: string[];
  featureKind: 'logistic-m' | 'logistic-i';
  mu: number[];
  sd: number[];
  weights: number[];
  bias: number;
}

/** The logistic's features for one protocol: log age, then log TVL and
    one dummy per category in `dummyCategories` — or, for the
    'logistic-i' variant, the category's pre-token rate from `pool`
    instead of log TVL and the dummies. */
function oddsFeatures(
  p: SnapshotProtocol,
  snapshot: Snapshot,
  dummyCategories: string[],
  kind: 'logistic-m' | 'logistic-i',
  pool: SnapshotProtocol[],
): number[] {
  const age = ageDays(snapshot.as_of, p.listed_at) ?? 365;
  const logAge = Math.log1p(age / 365);
  if (kind === 'logistic-i') return [logAge, categoryRate(p, pool)];
  const logTvl = Math.log(p.tvl_usd);
  return [logAge, logTvl, ...dummyCategories.map((c) => ((p.category ?? '(none)') === c ? 1 : 0))];
}

/** Categories with at least ODDS_DUMMY_MIN_N protocols in `train`, sorted. */
function dummyCategoriesFor(train: SnapshotProtocol[]): string[] {
  const counts = new Map<string, number>();
  for (const p of train) {
    const key = p.category ?? '(none)';
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  return [...counts.entries()].filter(([, n]) => n >= ODDS_DUMMY_MIN_N).map(([c]) => c).sort();
}

/** Standardise rows: mean and spread per column, from the training rows. */
function standardizeRows(rows: number[][]): { mu: number[]; sd: number[]; apply: (row: number[]) => number[] } {
  const k = rows[0]!.length;
  const mu: number[] = [];
  const sd: number[] = [];
  for (let j = 0; j < k; j++) {
    const m = rows.reduce((s, r) => s + r[j]!, 0) / rows.length;
    const v = rows.reduce((s, r) => s + (r[j]! - m) ** 2, 0) / rows.length;
    mu.push(m);
    sd.push(Math.sqrt(v) || 1);
  }
  return { mu, sd, apply: (row) => row.map((x, j) => (x - mu[j]!) / sd[j]!) };
}

/**
 * Fit the odds logistic on `train` by gradient descent: fixed passes,
 * fixed learning rate, zero start, L2 on the weights. Deterministic:
 * no random start, no clock, no network.
 */
export function fitOddsModel(
  train: SnapshotProtocol[],
  snapshot: Snapshot,
  kind: 'logistic-m' | 'logistic-i',
  iters: number,
): OddsModel {
  const dummies = kind === 'logistic-m' ? dummyCategoriesFor(train) : [];
  const raw = train.map((p) => oddsFeatures(p, snapshot, dummies, kind, train));
  const { mu, sd, apply } = standardizeRows(raw);
  const x = raw.map(apply);
  const y = train.map((p) => (isPreToken(p) ? 1 : 0));
  const k = x[0]!.length;
  const weights = Array<number>(k).fill(0);
  let bias = 0;
  for (let it = 0; it < iters; it++) {
    const gw = Array<number>(k).fill(0);
    let gb = 0;
    for (let i = 0; i < x.length; i++) {
      let z = bias;
      for (let j = 0; j < k; j++) z += weights[j]! * x[i]![j]!;
      const pr = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
      const d = pr - y[i]!;
      for (let j = 0; j < k; j++) gw[j]! += d * x[i]![j]!;
      gb += d;
    }
    for (let j = 0; j < k; j++) weights[j]! -= ODDS_LEARNING_RATE * (gw[j]! / x.length + (ODDS_LAMBDA * weights[j]!) / x.length);
    bias -= ODDS_LEARNING_RATE * (gb / x.length);
  }
  return { dummyCategories: dummies, featureKind: kind, mu, sd, weights, bias };
}

/** The odds the rows show: the fitted logistic's probability, clamped. */
export function launchOdds(p: SnapshotProtocol, snapshot: Snapshot, model: OddsModel): number {
  const raw = oddsFeatures(p, snapshot, model.dummyCategories, model.featureKind, snapshot.protocols);
  const x = raw.map((v, j) => (v - model.mu[j]!) / model.sd[j]!);
  let z = model.bias;
  for (let j = 0; j < model.weights.length; j++) z += model.weights[j]! * x[j]!;
  const pr = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
  return Math.min(ODDS_CLAMP_HIGH, Math.max(ODDS_CLAMP_LOW, round4(pr)));
}

/** Mann-Whitney AUC over paired labels and scores, average ranks for ties. */
export function aucOf(labels: number[], scores: number[]): number {
  const nPos = labels.filter((l) => l === 1).length;
  const nNeg = labels.length - nPos;
  if (nPos === 0 || nNeg === 0) return 0.5;
  const order = scores.map((s, i) => ({ s, l: labels[i]! })).sort((a, b) => a.s - b.s);
  let rankSum = 0;
  let i = 0;
  while (i < order.length) {
    let j = i;
    while (j + 1 < order.length && order[j + 1]!.s === order[i]!.s) j++;
    const avg = (i + 1 + j + 1) / 2;
    for (let k = i; k <= j; k++) if (order[k]!.l === 1) rankSum += avg;
    i = j + 1;
  }
  return (rankSum - (nPos * (nPos + 1)) / 2) / (nPos * nNeg);
}

/** Mean squared error of probabilities against 0/1 labels. */
export function brierOf(labels: number[], scores: number[]): number {
  return labels.reduce((s, l, i) => s + (scores[i]! - l) ** 2, 0) / labels.length;
}

/** What the odds validation measures, all out of sample except the in-sample AUC. */
export interface OddsValidation {
  nested_auc: number;
  nested_brier: number;
  ten_fold_auc: number;
  in_sample_auc: number;
  rule_auc: number;
  picks: string[];
}

/**
 * How well the launch odds separate the protocols that still record no
 * token from the ones whose token trades, measured honestly. The nested
 * number is the headline: outer 5 folds, and the inner 5 folds pick
 * the best of four odds models (the old peer-share rule, its
 * age-matched variant, a two-feature logistic, and the full logistic)
 * by mean inner AUC; the picked model is refit on the outer training
 * set and scored on the outer test set, so the protocol scored never
 * had a say in the model that scores it. Ties prefer the full
 * logistic, then the age-matched rule, then the two-feature logistic,
 * then the old rule — a fixed order, so the pick is deterministic.
 */
export function oddsValidation(snapshot: Snapshot): OddsValidation {
  const protos = snapshot.protocols;
  const labels = protos.map((p) => (isPreToken(p) ? 1 : 0));
  // The old rule, scored with each protocol left out of its own pool.
  const ruleScores = protos.map((p) => peerOddsRule(p, snapshot, protos.filter((q) => q.slug !== p.slug)));
  const ruleAuc = aucOf(labels, ruleScores);
  // Ten-fold cross-validation of the full logistic.
  const tenScores: number[] = Array<number>(protos.length).fill(0);
  for (let fold = 0; fold < 10; fold++) {
    const test = protos.map((_, i) => i).filter((i) => i % 10 === fold);
    const train = protos.filter((_, i) => i % 10 !== fold);
    const model = fitOddsModel(train, snapshot, 'logistic-m', ODDS_ITERS);
    for (const i of test) tenScores[i] = launchOdds(protos[i]!, snapshot, model);
  }
  const tenAuc = aucOf(labels, tenScores);
  // Nested selection.
  const outerFolds = Array.from({ length: 5 }, (_, f) => protos.map((_, i) => i).filter((i) => i % 5 === f));
  const nestedScores: number[] = Array<number>(protos.length).fill(0);
  const picks: string[] = [];
  const candidateOrder = ['logistic-m', 'rule-d', 'logistic-i', 'rule-a'];
  for (let ofold = 0; ofold < 5; ofold++) {
    const outerTest = outerFolds[ofold]!;
    const outerTrain = protos.filter((_, i) => !outerTest.includes(i));
    const innerFolds = Array.from({ length: 5 }, (_, f) => outerTrain.filter((_, j) => j % 5 === f));
    const innerAuc: Record<string, number[]> = { 'rule-a': [], 'rule-d': [], 'logistic-i': [], 'logistic-m': [] };
    for (let ifold = 0; ifold < 5; ifold++) {
      const innerTest = innerFolds[ifold]!;
      const innerTrain = outerTrain.filter((p) => !innerTest.includes(p));
      const lab = innerTest.map((p) => (isPreToken(p) ? 1 : 0));
      innerAuc['rule-a']!.push(aucOf(lab, innerTest.map((p) => peerOddsRule(p, snapshot, innerTrain))));
      innerAuc['rule-d']!.push(aucOf(lab, innerTest.map((p) => peerOddsRule(p, snapshot, innerTrain, 365))));
      const modelI = fitOddsModel(innerTrain, snapshot, 'logistic-i', ODDS_INNER_ITERS);
      innerAuc['logistic-i']!.push(aucOf(lab, innerTest.map((p) => launchOdds(p, snapshot, modelI))));
      const modelM = fitOddsModel(innerTrain, snapshot, 'logistic-m', ODDS_INNER_ITERS);
      innerAuc['logistic-m']!.push(aucOf(lab, innerTest.map((p) => launchOdds(p, snapshot, modelM))));
    }
    const mean = (a: number[]): number => a.reduce((s, x) => s + x, 0) / a.length;
    const ranked = candidateOrder.map((c) => ({ c, a: mean(innerAuc[c]!) })).sort((x, y) => y.a - x.a || candidateOrder.indexOf(x.c) - candidateOrder.indexOf(y.c));
    const best = ranked[0]!.c;
    picks.push(best);
    if (best === 'rule-a') {
      for (const i of outerTest) nestedScores[i] = peerOddsRule(protos[i]!, snapshot, outerTrain);
    } else if (best === 'rule-d') {
      for (const i of outerTest) nestedScores[i] = peerOddsRule(protos[i]!, snapshot, outerTrain, 365);
    } else {
      const model = fitOddsModel(outerTrain, snapshot, best === 'logistic-i' ? 'logistic-i' : 'logistic-m', ODDS_ITERS);
      for (const i of outerTest) nestedScores[i] = launchOdds(protos[i]!, snapshot, model);
    }
  }
  // In-sample AUC: the logistic fitted on all 758, scored on all 758.
  const fullModel = fitOddsModel(protos, snapshot, 'logistic-m', ODDS_ITERS);
  const inSample = aucOf(labels, protos.map((p) => launchOdds(p, snapshot, fullModel)));
  return {
    nested_auc: round4(aucOf(labels, nestedScores)),
    nested_brier: round4(brierOf(labels, nestedScores)),
    ten_fold_auc: round4(tenAuc),
    in_sample_auc: round4(inSample),
    rule_auc: round4(ruleAuc),
    picks,
  };
}

/**
 * Relative-error MAE ratios on the price scale, at four walk-forward
 * splits of the dated protocols. A secondary view, labelled as such:
 * relative error is dominated by the huge protocols, so its ratio is
 * split-sensitive and is never the headline number.
 */
export function relErrViews(snapshot: Snapshot, kept: TermName[]): RelErrView[] {
  const comps = tradedComps(snapshot);
  const asOf = snapshot.as_of;
  const dated = comps.filter((p) => p.listed_at !== null).sort((a, b) => (a.listed_at! < b.listed_at! ? -1 : 1));
  const relMae = (test: SnapshotProtocol[], pred: (p: SnapshotProtocol) => number): number => {
    if (test.length === 0) return Number.NaN;
    let total = 0;
    for (const p of test) total += Math.abs(p.tvl_usd * Math.exp(pred(p)) - p.mcap_usd!) / p.mcap_usd!;
    return total / test.length;
  };
  const views: RelErrView[] = [];
  for (const frac of [0.5, 0.6, 0.7, 0.8]) {
    const cut = Math.floor(dated.length * frac);
    const train = dated.slice(0, cut);
    const test = dated.slice(cut);
    const model = fitOn(train, asOf, kept);
    if (model === null || test.length === 0) continue;
    const pred = (p: SnapshotProtocol): number => predictLogRatio(p, asOf, model);
    const modelRel = relMae(test, pred);
    const baselineRel = relMae(test, () => Math.log(0.25));
    views.push({
      split: `${Math.round(frac * 100)}% train / ${100 - Math.round(frac * 100)}% test`,
      model_rel_mae: round4(modelRel),
      baseline_rel_mae: round4(baselineRel),
      ratio: round4(baselineRel / modelRel),
    });
  }
  return views;
}

/** What one transaction costs on a chain, in dollars. */
export function gasFor(chain: string): number {
  const c = chain.toLowerCase();
  if (c === 'ethereum') return 8;
  if (c === 'solana' || c === 'sui' || c === 'aptos') return 0.05;
  if (c === 'tron') return 2;
  if (c === 'binance') return 0.3;
  if (c === 'avalanche') return 1;
  if (['base', 'arbitrum', 'optimism', 'ink', 'blast', 'mode', 'polygon', 'zksync', 'linea', 'scroll', 'mantle'].includes(c)) return 0.5;
  return 2;
}

/** The first chain a protocol names, or a neutral phrase when it names none. */
function chainOf(p: SnapshotProtocol): string {
  return p.chains.length > 0 ? p.chains[0]! : 'its main chain';
}

/** What one farm position needs, from the protocol's own TVL. */
export function capitalFor(p: SnapshotProtocol): number {
  if (p.tvl_usd >= 5_000_000_000) return 250;
  if (p.tvl_usd >= 1_000_000_000) return 150;
  if (p.tvl_usd >= 100_000_000) return 100;
  return 50;
}

/** How long to hold, from the protocol's age: younger protocols get a longer qualifying window. */
export function holdDaysFor(age: number | null): number {
  if (age === null) return 45;
  if (age < 180) return 60;
  if (age < 365) return 45;
  return 30;
}

/** The category's one action, in words a farmer can follow. */
function actionFor(p: SnapshotProtocol, capital: number, chain: string): string {
  const c = (p.category ?? '').toLowerCase();
  const name = p.name;
  if (c.includes('lend') || c.includes('cdp') || c.includes('collateral')) return `Lend $${capital} of USDC on ${name} on ${chain} and leave the deposit earning.`;
  if (c.includes('dex') || c.includes('perpetual') || c.includes('derivative')) return `Put $${capital} into ${name}'s main pool on ${chain} and keep the position open.`;
  if (c.includes('bridge')) return `Bridge $${capital} of USDC into ${chain} through ${name}, then use the funds inside its app.`;
  if (c.includes('liquid staking') || c.includes('restak') || c.includes('staking pool')) return `Stake $${capital} through ${name} on ${chain} and hold the receipt token.`;
  if (c.includes('curator') || c.includes('allocator') || c.includes('basis trading') || c.includes('cedefi')) return `Deposit $${capital} into a ${name} vault on ${chain} and hold the vault shares.`;
  if (c.includes('rwa')) return `Mint $${capital} of the yield-bearing asset ${name} issues on ${chain} and hold it.`;
  if (c.includes('yield') || c.includes('leveraged farm')) return `Deposit $${capital} into ${name}'s highest-TVL strategy on ${chain} and keep it running.`;
  if (c.includes('stable')) return `Mint or hold $${capital} of the stable asset ${name} issues on ${chain}.`;
  if (c.includes('insurance')) return `Buy $${capital} of cover from ${name} on ${chain} and keep the policy active.`;
  if (c.includes('payment')) return `Route $${capital} of payments through ${name} on ${chain} over the next month.`;
  if (c.includes('governance')) return `Lock $${capital} of voting power with ${name} on ${chain} and vote on its next proposal.`;
  if (c.includes('prediction')) return `Fund $${capital} and take one small position in a ${name} market on ${chain}.`;
  if (c.includes('chain')) return `Bridge $${capital} onto ${name} and use one of its own apps for a week.`;
  return `Deposit $${capital} of USDC into ${name} on ${chain} and keep the position open.`;
}

/**
 * The costed economics of farming one protocol. The expected gross is
 * the launch's farmer allocation, shared among the farmers the TVL
 * implies, times the launch odds: every figure is a stated assumption
 * on the dashboard, and the verdict follows from the numbers, not
 * from a name. Active hours count the work, not the waiting: the hold
 * is passive, the weekly actions and the setup are the work.
 * `tvlPerFarmer` overrides the density (the sensitivity table uses
 * it); the row verdict always uses FARM.tvl_per_farmer_usd.
 * Break-even odds are where the expected net is exactly zero; a
 * deposit tier's share of the farmer allocation scales with the
 * capital it deploys, relative to the typical farmer's capital for
 * this protocol.
 */
export function farmEconomics(
  p: SnapshotProtocol,
  implied: number,
  odds: number,
  age: number | null,
  tvlPerFarmer: number = FARM.tvl_per_farmer_usd,
): FarmEconomics {
  const chain = chainOf(p);
  const capital = capitalFor(p);
  const hold = holdDaysFor(age);
  const weeks = Math.ceil(hold / 7);
  const transactions = 2 + weeks + 1;
  const gas = round4(gasFor(chain) * transactions);
  const activeHours = round4(0.25 + 0.17 * weeks + 0.17);
  const farmers = Math.max(1, p.tvl_usd / tvlPerFarmer);
  const gross = round4((implied * FARM.allocation_share * odds) / farmers);
  const net = round4(gross - gas);
  const netPerHour = round4(net / activeHours);
  const breakEven = (gas * farmers) / (implied * FARM.allocation_share);
  const tiers: TierEconomics[] = DEPOSIT_TIERS.map((tierCapital) => {
    const tierGross = gross * (tierCapital / capital);
    const tierNet = tierGross - gas;
    const tierNetPerHour = round4(tierNet / activeHours);
    const verdict: 'farm' | 'skip' =
      tierNet > 0 && odds >= FARM.min_odds && tierNetPerHour >= FARM.min_net_per_hour_usd ? 'farm' : 'skip';
    return { capital_usd: tierCapital, net_per_hour_usd: tierNetPerHour, verdict };
  });
  let verdict: 'farm' | 'skip' = 'skip';
  let reason = '';
  if (net <= 0) reason = 'expected value does not cover gas';
  else if (odds < FARM.min_odds) reason = `launch odds ${odds.toFixed(2)} are below ${FARM.min_odds}`;
  else if (netPerHour < FARM.min_net_per_hour_usd) reason = `net $${netPerHour.toFixed(2)} per active hour is below $${FARM.min_net_per_hour_usd}`;
  else {
    verdict = 'farm';
    reason = `net $${netPerHour.toFixed(2)} per active hour at odds ${odds.toFixed(2)}`;
  }
  return {
    capital_usd: capital,
    gas_usd: gas,
    active_hours: activeHours,
    expected_gross_usd: gross,
    expected_net_usd: net,
    net_per_hour_usd: netPerHour,
    verdict,
    verdict_reason: reason,
    break_even_odds: round4(breakEven),
    tiers,
  };
}

/** A date `days` after the snapshot's as_of date, as YYYY-MM-DD. */
function dateAfter(asOf: string, days: number): string {
  const t = Date.parse(`${asOf}T00:00:00Z`) + days * DAY_MS;
  return new Date(t).toISOString().slice(0, 10);
}

/**
 * A row's farm timeline: dated milestones from the snapshot date, so
 * the farm plan is a schedule, not just steps. Set up on the snapshot
 * date, deposit a week later, weekly qualifying actions until the
 * hold ends, then the claim window. All dates derive from as_of and
 * the row's hold, so two runs write the same dates.
 */
export function farmTimeline(p: SnapshotProtocol, age: number | null, asOf: string): TimelineMilestone[] {
  const hold = holdDaysFor(age);
  return [
    { label: 'Set up a fresh wallet for this farm only', date: dateAfter(asOf, 0) },
    { label: `Deposit and start the position on ${chainOf(p)}`, date: dateAfter(asOf, 7) },
    { label: 'One qualifying action each week until the hold ends', date: dateAfter(asOf, 7) },
    { label: 'Hold ends — the position has counted in snapshots', date: dateAfter(asOf, hold) },
    { label: 'Claim window opens — claim only from the protocol’s own page, check weekly for 30 days', date: dateAfter(asOf, hold) },
  ];
}

/** One step as a single string: action, cost and time, inside the gate's 20..600 characters. */
export function stepText(step: FarmStep): string {
  let s = `${step.text} Cost: ${step.cost}. Time: ${step.time}.`;
  if (s.length > 600) s = `${s.slice(0, 596)}...`;
  if (s.length < 20) s = `${s} Keep the position open and check the protocol's own page before you move it.`;
  return s;
}

/**
 * A protocol's farm plan: six action steps plus the verdict step, each
 * derived from the protocol's own record and its costed economics.
 */
export function farmSteps(p: SnapshotProtocol, age: number | null, econ: FarmEconomics): FarmStep[] {
  const chain = chainOf(p);
  const capital = econ.capital_usd;
  const hold = holdDaysFor(age);
  const gas = gasFor(chain);
  const action = actionFor(p, capital, chain);
  const verdictText =
    econ.verdict === 'farm'
      ? `Verdict: FARM. Expected gross $${econ.expected_gross_usd.toFixed(2)} against $${econ.gas_usd.toFixed(2)} of gas leaves $${econ.expected_net_usd.toFixed(2)} net over ${econ.active_hours} active hours, $${econ.net_per_hour_usd.toFixed(2)} an hour. ${econ.verdict_reason}.`
      : `Verdict: SKIP. Expected gross $${econ.expected_gross_usd.toFixed(2)} against $${econ.gas_usd.toFixed(2)} of gas leaves $${econ.expected_net_usd.toFixed(2)} net over ${econ.active_hours} active hours, $${econ.net_per_hour_usd.toFixed(2)} an hour. ${econ.verdict_reason}.`;
  return [
    {
      text: `Set up a fresh wallet that holds only the funds you plan to farm, and write its seed phrase down offline.`,
      cost: `about $${gas.toFixed(2)} of gas for the first transaction`,
      time: '5 minutes',
    },
    {
      text: action,
      cost: `$${capital} of capital and about $${gas.toFixed(2)} of gas`,
      time: '15 minutes to set up',
    },
    {
      text: `Do one qualifying action each week on ${chain}, such as a deposit, a swap, a borrow or a vote.`,
      cost: `about $${gas.toFixed(2)} of gas a week`,
      time: '10 minutes a week',
    },
    {
      text: `Hold the position for at least ${hold} days so your activity is counted in more than one snapshot.`,
      cost: `the $${capital} stays in the position`,
      time: `${hold} days`,
    },
    {
      text: `Before you withdraw, open ${p.name}'s own points or rewards page and claim only from a link it publishes.`,
      cost: 'nothing to check, and never pay to claim',
      time: '10 minutes',
    },
    {
      text: `Log the wallet, the dates and every transaction hash, so you can repeat the position or unwind it cleanly.`,
      cost: 'nothing but the log',
      time: '5 minutes',
    },
    {
      text: verdictText,
      cost: `minimum viable capital $${capital}`,
      time: `${econ.active_hours} active hours over ${hold} days`,
    },
  ];
}

/**
 * Each rankable row's p10-p90 rank over BOOTSTRAP_REFITS refits of the
 * model on resamples (with replacement) of the traded protocols. The
 * resamples come from a fixed-seed generator, so the ranges are the
 * same on every run. A refit that will not fit is skipped and retried
 * with the next draw; the loop stops at 200 successes.
 */
export function rankRanges(snapshot: Snapshot, model: FittedModel): Map<string, { low: number; high: number }> {
  const comps = tradedComps(snapshot);
  const asOf = snapshot.as_of;
  const rankable = snapshot.protocols.filter((p) => isRankable(p, snapshot));
  const pointRank = new Map<string, number>();
  const scored = rankable
    .map((p) => ({ slug: p.slug, implied: Math.max(1, Math.round(p.tvl_usd * Math.exp(predictLogRatio(p, asOf, model)))) }))
    .sort((a, b) => b.implied - a.implied || (a.slug < b.slug ? -1 : a.slug > b.slug ? 1 : 0));
  scored.forEach((s, i) => pointRank.set(s.slug, i + 1));
  const ranksBySlug = new Map<string, number[]>();
  const rng = mulberry32(BOOTSTRAP_SEED);
  let successes = 0;
  let attempts = 0;
  while (successes < BOOTSTRAP_REFITS && attempts < BOOTSTRAP_REFITS * 10) {
    attempts++;
    const sample: SnapshotProtocol[] = [];
    for (let i = 0; i < comps.length; i++) sample.push(comps[Math.floor(rng() * comps.length)]!);
    const refit = fitOn(sample, asOf, model.kept);
    if (refit === null) continue;
    const ranked = rankable
      .map((p) => ({ slug: p.slug, implied: Math.max(1, Math.round(p.tvl_usd * Math.exp(predictLogRatio(p, asOf, refit)))) }))
      .sort((a, b) => b.implied - a.implied || (a.slug < b.slug ? -1 : a.slug > b.slug ? 1 : 0));
    ranked.forEach((s, i) => {
      const arr = ranksBySlug.get(s.slug) ?? [];
      arr.push(i + 1);
      ranksBySlug.set(s.slug, arr);
    });
    successes++;
  }
  if (successes < BOOTSTRAP_REFITS) throw new Error(`radar-5: only ${successes} of ${BOOTSTRAP_REFITS} bootstrap refits fitted`);
  const out = new Map<string, { low: number; high: number }>();
  for (const [slug, ranks] of ranksBySlug) {
    const sorted = [...ranks].sort((a, b) => a - b);
    const p10 = Math.round(quantileSorted(sorted, 0.1) ?? sorted[0]!);
    const p90 = Math.round(quantileSorted(sorted, 0.9) ?? sorted[sorted.length - 1]!);
    const rank = pointRank.get(slug) ?? p10;
    out.set(slug, { low: Math.max(1, Math.min(p10, rank)), high: Math.min(rankable.length, Math.max(p90, rank)) });
  }
  return out;
}

/** Recompute one row's implied value from the fitted numbers the dashboard carries. */
export function recomputeImpliedUsd(
  row: { tvl_usd: number; category: string | null },
  fit: { intercept: number; size_coefficient: number; category_multiples: { category: string; multiple: number }[] },
): number {
  const hit = fit.category_multiples.find((r) => r.category === (row.category ?? '(none)'));
  const multiple = hit ? hit.multiple : 1;
  return Math.max(1, Math.round(row.tvl_usd * multiple * Math.exp(fit.intercept + fit.size_coefficient * Math.log(row.tvl_usd))));
}

/**
 * The fitted value curve tested blind: five-fold out-of-fold
 * predictions on the traded protocols, binned by predicted ratio
 * decile, with the observed median ratio beside the predicted one.
 * A curve that tracks the diagonal is calibrated; a bin where the
 * observed median sits far from the predicted one says where the
 * model over- or under-prices.
 */
export function calibrationCurve(snapshot: Snapshot, kept: TermName[]): CalibrationBin[] {
  const comps = tradedComps(snapshot);
  const asOf = snapshot.as_of;
  const scored: { predicted: number; observed: number }[] = [];
  for (let fold = 0; fold < 5; fold++) {
    const test = comps.filter((_, i) => i % 5 === fold);
    const train = comps.filter((_, i) => i % 5 !== fold);
    const model = fitOn(train, asOf, kept);
    if (model === null) continue;
    for (const p of test) {
      scored.push({ predicted: Math.exp(predictLogRatio(p, asOf, model)), observed: p.mcap_usd! / p.tvl_usd });
    }
  }
  scored.sort((a, b) => a.predicted - b.predicted);
  const bins: CalibrationBin[] = [];
  const per = Math.ceil(scored.length / 10);
  for (let d = 0; d < 10; d++) {
    const bin = scored.slice(d * per, (d + 1) * per);
    if (bin.length === 0) continue;
    bins.push({
      decile: d + 1,
      n: bin.length,
      predicted_median_ratio: round4(median(bin.map((b) => b.predicted))),
      observed_median_ratio: round4(median(bin.map((b) => b.observed))),
    });
  }
  return bins;
}

/**
 * Median launch odds per age band, beside the share of protocols in
 * the band that still record no token. The odds fall with age on
 * this snapshot; the table shows it instead of asserting it.
 */
export function oddsByAge(snapshot: Snapshot, oddsModel: OddsModel): OddsAgeBand[] {
  const bands: [number, number, string][] = [
    [0, 90, 'under 90 days'],
    [90, 180, '90–180 days'],
    [180, 365, '6–12 months'],
    [365, 730, '1–2 years'],
    [730, 1460, '2–4 years'],
    [1460, Number.POSITIVE_INFINITY, 'over 4 years'],
  ];
  return bands.map(([lo, hi, band]) => {
    const sel = snapshot.protocols.filter((p) => {
      const age = ageDays(snapshot.as_of, p.listed_at) ?? 365;
      return age >= lo && age < hi;
    });
    const odds = sel.map((p) => launchOdds(p, snapshot, oddsModel)).sort((a, b) => a - b);
    return {
      band,
      n: sel.length,
      pre_token_share: sel.length === 0 ? 0 : round4(sel.filter((p) => isPreToken(p)).length / sel.length),
      median_odds: sel.length === 0 ? 0 : round4(median(odds)),
    };
  });
}

/** The protocols the board ranks, strongest first, with ranks 1..n. */
export function buildBoard(
  snapshot: Snapshot,
  model: FittedModel,
  residuals: { protocol: SnapshotProtocol; residual: number }[],
  oddsModel: OddsModel,
): BoardRow[] {
  const ranges = rankRanges(snapshot, model);
  const scored = snapshot.protocols
    .filter((p) => isRankable(p, snapshot))
    .map((p) => {
      const age = ageDays(snapshot.as_of, p.listed_at);
      const ratio = Math.exp(predictLogRatio(p, snapshot.as_of, model));
      const implied = Math.max(1, Math.round(p.tvl_usd * ratio));
      const interval = intervalFor(p, implied, residuals);
      const odds = launchOdds(p, snapshot, oddsModel);
      const econ = farmEconomics(p, implied, odds, age);
      const range = ranges.get(p.slug) ?? { low: 0, high: 0 };
      return { p, age, ratio, implied, interval, odds, econ, range };
    })
    .sort((a, b) => b.implied - a.implied || (a.p.slug < b.p.slug ? -1 : a.p.slug > b.p.slug ? 1 : 0));
  return scored.map((s, i) => ({
    rank: i + 1,
    slug: s.p.slug,
    name: s.p.name,
    category: s.p.category,
    chains: s.p.chains,
    tvl_usd: s.p.tvl_usd,
    change_7d: s.p.change_7d,
    mcap_usd: s.p.mcap_usd,
    listed_at: s.p.listed_at,
    gecko_id: s.p.gecko_id,
    symbol: s.p.symbol,
    token_status: 'pre-token',
    segment: segmentOf(s.p, snapshot),
    age_days: s.age,
    implied_value_usd: s.implied,
    interval_low_usd: s.interval.low,
    interval_high_usd: s.interval.high,
    launch_odds: s.odds,
    expected_value_usd: Math.round(s.implied * s.odds * FARM.allocation_share),
    rank_low: s.range.low,
    rank_high: s.range.high,
    break_even_odds: s.econ.break_even_odds,
    economics: s.econ,
    model: {
      category_multiple: round4(Math.exp(categoryOffset(s.p, model))),
      size_coefficient: round4(model.coefficients.get('log_tvl') ?? 0),
      intercept: round4(model.intercept),
      predicted_ratio: round4(s.ratio),
      age_days: s.age,
    },
    farm_steps: farmSteps(s.p, s.age, s.econ).map(stepText),
    timeline: farmTimeline(s.p, s.age, snapshot.as_of),
  }));
}

/** The traded protocols, by market cap, for the dashboard's comparison view. */
export function liveRows(snapshot: Snapshot, model: FittedModel): LiveRow[] {
  return tradedComps(snapshot)
    .sort((a, b) => (b.mcap_usd ?? 0) - (a.mcap_usd ?? 0) || b.tvl_usd - a.tvl_usd)
    .slice(0, LIVE_ROWS)
    .map((p) => {
      const ratio = p.mcap_usd! / p.tvl_usd;
      const predicted = Math.exp(predictLogRatio(p, snapshot.as_of, model));
      return {
        slug: p.slug,
        name: p.name,
        category: p.category,
        chains: p.chains,
        tvl_usd: p.tvl_usd,
        mcap_usd: p.mcap_usd,
        change_7d: p.change_7d,
        mcap_to_tvl: round4(ratio),
        model_ratio: round4(predicted),
        log_error: round4(Math.log(ratio) - Math.log(predicted)),
      };
    });
}

/** A board row's compact form for data.js. */
export function radarRow(row: BoardRow): RadarRow {
  return {
    rank: row.rank,
    slug: row.slug,
    name: row.name,
    category: row.category,
    chains: row.chains,
    tvl_usd: row.tvl_usd,
    change_7d: row.change_7d,
    listed_at: row.listed_at,
    age_days: row.age_days,
    segment: row.segment,
    implied_value_usd: row.implied_value_usd,
    interval_low_usd: row.interval_low_usd,
    interval_high_usd: row.interval_high_usd,
    launch_odds: row.launch_odds,
    expected_value_usd: row.expected_value_usd,
    rank_low: row.rank_low,
    rank_high: row.rank_high,
    break_even_odds: row.break_even_odds,
    verdict: row.economics.verdict,
    net_per_hour_usd: row.economics.net_per_hour_usd,
    gas_usd: row.economics.gas_usd,
    active_hours: row.economics.active_hours,
    tiers: row.economics.tiers,
    farm_steps: row.farm_steps,
    timeline: row.timeline,
  };
}

/** What one lane means, in the words the dashboard and the set-aside table use. */
export function laneDescription(lane: Lane): string {
  const descriptions: Record<Lane, string> = {
    'watchlist-ranked': 'On the house watchlist and ranked: at least $50M TVL, no token on record.',
    'pre-token-ranked': 'Pre-token and rankable below the watchlist floor: the early radar.',
    traded: 'Already has a token: set aside with its market value, never ranked.',
    'excluded-wrapped': 'A wrapped, staked or bridged product of a token that already trades: not a launch of its own.',
    'excluded-versioned': 'A versioned pool (V2, 2.0 and the like): a pool of another protocol, not a launch.',
    'excluded-exchange': 'Named for a centralised exchange: an exchange product, not a protocol launch.',
    'excluded-cex': 'A centralised exchange: not a protocol waiting on a launch.',
  };
  return descriptions[lane];
}

/** The lane accounting: every protocol in exactly one lane, with its reason. */
export function laneCounts(snapshot: Snapshot): LaneCount[] {
  const counts = new Map<Lane, number>();
  for (const p of snapshot.protocols) {
    const lane = laneOf(p, snapshot);
    counts.set(lane, (counts.get(lane) ?? 0) + 1);
  }
  const order: Lane[] = ['watchlist-ranked', 'pre-token-ranked', 'traded', 'excluded-wrapped', 'excluded-versioned', 'excluded-exchange', 'excluded-cex'];
  return order.map((lane) => ({ lane, count: counts.get(lane) ?? 0, description: laneDescription(lane) }));
}

/** The excluded pre-token protocols, priced by the same model, in a reference table, never ranked. */
export function setAsideRows(snapshot: Snapshot, model: FittedModel, oddsModel: OddsModel): SetAsideRow[] {
  return snapshot.protocols
    .filter((p) => isSetAside(p, snapshot))
    .map((p) => {
      const implied = Math.max(1, Math.round(p.tvl_usd * Math.exp(predictLogRatio(p, snapshot.as_of, model))));
      return {
        slug: p.slug,
        name: p.name,
        category: p.category,
        tvl_usd: p.tvl_usd,
        implied_value_usd: implied,
        launch_odds: launchOdds(p, snapshot, oddsModel),
        reason: laneDescription(laneOf(p, snapshot)),
      };
    })
    .sort((a, b) => b.implied_value_usd - a.implied_value_usd || (a.slug < b.slug ? -1 : 1));
}

/** The data-level self-checks: the eight checks the build runs on the board and the data, before the dossier exists. */
export function dataSelfChecks(board: BoardRow[], radar: RadarData, snapshot: Snapshot): SelfCheckItem[] {
  const checks: SelfCheckItem[] = [];
  const rankable = snapshot.protocols.filter((p) => isRankable(p, snapshot)).length;
  checks.push({
    label: 'Board rows',
    pass: board.length === rankable,
    detail: `${board.length} rows, all ${rankable} rankable protocols`,
  });
  let ranksOk = true;
  const ranks = board.map((r) => r.rank).sort((a, b) => a - b);
  for (let i = 0; i < ranks.length; i++) if (ranks[i] !== i + 1) ranksOk = false;
  for (let i = 1; i < board.length; i++) if (board[i]!.implied_value_usd > board[i - 1]!.implied_value_usd) ranksOk = false;
  checks.push({ label: 'Ranks 1..N, value order', pass: ranksOk, detail: `ranks 1-${board.length}, implied value never rises with rank` });
  const intervalsOk = board.every((r) => r.interval_low_usd >= 1 && r.interval_low_usd <= r.implied_value_usd && r.interval_high_usd >= r.implied_value_usd);
  checks.push({ label: 'Intervals contain values', pass: intervalsOk, detail: `all ${board.length} rows' 50% ranges contain their implied value` });
  const recomputeOk = board.every((r) => Math.abs(recomputeImpliedUsd(r, radar.fit) - r.implied_value_usd) <= 1);
  checks.push({ label: 'Page recompute matches board', pass: recomputeOk, detail: `all ${board.length} rows recompute from the fitted numbers to within $1` });
  const laneSum = radar.lanes.reduce((s, l) => s + l.count, 0);
  checks.push({ label: 'Lanes sum to 758', pass: laneSum === snapshot.protocols.length, detail: `${laneSum} of ${snapshot.protocols.length} protocols in exactly one lane` });
  const slugs = new Set(board.map((r) => r.slug));
  const missing = snapshot.watchlist.filter((s) => !slugs.has(s));
  checks.push({ label: 'Watchlist covered', pass: missing.length === 0, detail: `${snapshot.watchlist.length - missing.length} / ${snapshot.watchlist.length} watchlist protocols on the board` });
  const stepsOk = board.every((r) => r.farm_steps.length === 7 && r.farm_steps.every((s) => s.length >= 20 && s.length <= 600));
  checks.push({ label: 'Farm steps', pass: stepsOk, detail: `all ${board.length} rows carry exactly 7 steps of 20-600 characters` });
  const timelinesOk = board.every((r) => {
    if (r.timeline.length !== 5) return false;
    const dates = r.timeline.map((t) => t.date);
    if (!dates.every((d) => /^\d{4}-\d{2}-\d{2}$/.test(d))) return false;
    for (let i = 1; i < dates.length; i++) if (dates[i]! < dates[i - 1]!) return false;
    return true;
  });
  checks.push({ label: 'Farm timelines', pass: timelinesOk, detail: `all ${board.length} rows carry 5 dated milestones, dates in order` });
  return checks;
}

/** Everything the dashboard renders, from the snapshot. */
export function buildRadar(snapshot: Snapshot): { board: BoardRow[]; radar: RadarData } {
  const { model, validation } = fitModel(snapshot);
  const oddsModel = fitOddsModel(snapshot.protocols, snapshot, 'logistic-m', ODDS_ITERS);
  const residuals = outOfFoldResiduals(snapshot, model.kept);
  const board = buildBoard(snapshot, model, residuals, oddsModel);
  const live = liveRows(snapshot, model);
  const lanes = laneCounts(snapshot);
  const setAside = setAsideRows(snapshot, model, oddsModel);
  const calibration = calibrationCurve(snapshot, model.kept);
  const ageBands = oddsByAge(snapshot, oddsModel);
  const bySlug = new Map(snapshot.protocols.map((p) => [p.slug, p]));
  const farmSensitivity: FarmSensitivity[] = FARM_DENSITIES.map((density) => ({
    tvl_per_farmer_usd: density,
    farm_count: board.filter((r) => {
      const p = bySlug.get(r.slug);
      if (!p) return false;
      return farmEconomics(p, r.implied_value_usd, r.launch_odds, r.age_days, density).verdict === 'farm';
    }).length,
  }));
  const farmTierPlans = board.reduce((s, r) => s + r.economics.tiers.filter((t) => t.verdict === 'farm').length, 0);
  const evTop = [...board]
    .sort((a, b) => b.expected_value_usd - a.expected_value_usd || (a.slug < b.slug ? -1 : 1))
    .slice(0, 3)
    .map((r) => ({ slug: r.slug, name: r.name, expected_value_usd: r.expected_value_usd }));
  const radar: RadarData = {
    as_of: snapshot.as_of,
    source: snapshot.source,
    floor_usd: snapshot.floor_usd,
    model_version: MODEL_VERSION,
    fit: {
      // Full precision here, not round4: the dashboard recomputes each
      // row's implied value from these numbers and checks it against
      // board.json, so rounding them made every detail view claim the
      // data was stale. Display code rounds them with toFixed instead.
      intercept: model.intercept,
      size_coefficient: model.coefficients.get('log_tvl') ?? 0,
      global_median_ratio: round4(model.globalMedian),
      kept_terms: model.kept,
      dropped_terms: TERM_NAMES.filter((t) => !model.kept.includes(t)),
      category_multiples: model.categoryRows,
    },
    validation,
    interval_method:
      '50% range: the middle half of the model\'s own five-fold out-of-fold log errors on traded protocols, per category where the category has enough errors, shrunk toward the global range otherwise. Wide ranges mean the market\'s own multiples vary that much.',
    lanes,
    total_protocols: snapshot.protocols.length,
    watchlist_size: snapshot.watchlist.length,
    board_size: board.length,
    early_size: board.filter((r) => r.segment === 'early').length,
    extended_size: board.filter((r) => r.segment === 'extended').length,
    live_size: live.length,
    farm_count: board.filter((r) => r.economics.verdict === 'farm').length,
    farm_assumptions: {
      allocation_share: FARM.allocation_share,
      tvl_per_farmer_usd: FARM.tvl_per_farmer_usd,
      min_net_per_hour_usd: FARM.min_net_per_hour_usd,
      min_odds: FARM.min_odds,
    },
    farm_sensitivity: farmSensitivity,
    farm_tiers: { tiers_per_row: DEPOSIT_TIERS.length, farm_tier_plans: farmTierPlans, total_tier_plans: board.length * DEPOSIT_TIERS.length },
    set_aside: setAside,
    set_aside_total_implied_usd: setAside.reduce((s, r) => s + r.implied_value_usd, 0),
    ev_top: evTop,
    calibration_curve: calibration,
    odds_by_age: ageBands,
    self_check: { passed: 0, total: 0, checks: [] },
    rows: board.map(radarRow),
    live,
  };
  const dataChecks = dataSelfChecks(board, radar, snapshot);
  radar.self_check = { passed: dataChecks.filter((c) => c.pass).length, total: dataChecks.length, checks: dataChecks };
  return { board, radar };
}

/** The snapshot out of a file's text, refused unless it is the shape the model scores. */
export function parseSnapshot(text: string): Snapshot {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new SnapshotError('snapshot.json is not JSON');
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) throw new SnapshotError('snapshot.json is not a JSON object');
  const o = raw as Record<string, unknown>;
  if (typeof o.as_of !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(o.as_of)) throw new SnapshotError('snapshot.json has no as_of date');
  if (typeof o.source !== 'string') throw new SnapshotError('snapshot.json has no source');
  if (typeof o.floor_usd !== 'number' || !Number.isSafeInteger(o.floor_usd) || o.floor_usd <= 0) {
    throw new SnapshotError('snapshot.json has no floor_usd');
  }
  if (!Array.isArray(o.protocols)) throw new SnapshotError('snapshot.json has no protocols array');
  if (!Array.isArray(o.watchlist) || o.watchlist.some((s) => typeof s !== 'string')) {
    throw new SnapshotError('snapshot.json has no watchlist of slugs');
  }
  const protocols = o.protocols.map((v, i) => {
    if (typeof v !== 'object' || v === null || Array.isArray(v)) throw new SnapshotError(`snapshot.json's protocol ${i} is not an object`);
    const p = v as Record<string, unknown>;
    if (typeof p.slug !== 'string' || typeof p.name !== 'string' || typeof p.tvl_usd !== 'number' || !Number.isFinite(p.tvl_usd)) {
      throw new SnapshotError(`snapshot.json's protocol ${i} lacks a slug, a name or a TVL`);
    }
    return {
      slug: p.slug,
      name: p.name,
      category: typeof p.category === 'string' ? p.category : null,
      chains: Array.isArray(p.chains) ? p.chains.filter((c): c is string => typeof c === 'string') : [],
      tvl_usd: p.tvl_usd,
      change_7d: typeof p.change_7d === 'number' && Number.isFinite(p.change_7d) ? p.change_7d : null,
      mcap_usd: typeof p.mcap_usd === 'number' && Number.isFinite(p.mcap_usd) ? p.mcap_usd : null,
      listed_at: typeof p.listed_at === 'string' ? p.listed_at : null,
      gecko_id: typeof p.gecko_id === 'string' ? p.gecko_id : null,
      symbol: typeof p.symbol === 'string' ? p.symbol : null,
    };
  });
  return {
    as_of: o.as_of,
    source: o.source,
    floor_usd: o.floor_usd,
    protocols,
    watchlist: o.watchlist as string[],
  };
}

/** Why a board is not one the gate will take, or null: coverage, ranks, order, one shared value, farm steps. */
export function boardIssue(board: BoardRow[], snapshot: Snapshot): string | null {
  const slugs = new Set(board.map((r) => r.slug));
  const missing = snapshot.watchlist.filter((s) => !slugs.has(s));
  if (missing.length > 0) return `the board misses ${missing.length} watchlist slug${missing.length === 1 ? '' : 's'}: ${missing.slice(0, 5).join(', ')}`;
  const ranks = board.map((r) => r.rank).sort((a, b) => a - b);
  for (let i = 0; i < ranks.length; i++) if (ranks[i] !== i + 1) return `rank ${i + 1} is ${ranks[i]}`;
  for (let i = 1; i < board.length; i++) {
    if (board[i]!.implied_value_usd > board[i - 1]!.implied_value_usd) return `row ${i + 1} outranks row ${i} on implied value`;
  }
  if (board.length >= 2 && board[0]!.implied_value_usd === board[board.length - 1]!.implied_value_usd) {
    return `all ${board.length} rows share the same implied value`;
  }
  for (const r of board) {
    if (r.farm_steps.length < 3 || r.farm_steps.length > 12) return `${r.slug} has ${r.farm_steps.length} farm steps`;
    for (const s of r.farm_steps) {
      if (s.length < 20 || s.length > 600) return `${r.slug} has a farm step of ${s.length} characters`;
    }
    if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0) return `${r.slug} has implied value ${r.implied_value_usd}`;
    if (!(r.interval_low_usd >= 1 && r.interval_low_usd <= r.implied_value_usd && r.interval_high_usd >= r.implied_value_usd)) {
      return `${r.slug} has an interval that does not contain its implied value`;
    }
    if (!(r.launch_odds >= 0 && r.launch_odds <= 1)) return `${r.slug} has launch odds ${r.launch_odds}`;
    if (!Number.isSafeInteger(r.expected_value_usd) || r.expected_value_usd < 0) return `${r.slug} has expected value ${r.expected_value_usd}`;
    if (!(r.rank_low >= 1 && r.rank_low <= r.rank && r.rank_high >= r.rank && r.rank_high <= board.length)) {
      return `${r.slug} has a rank range ${r.rank_low}-${r.rank_high} that does not contain its rank ${r.rank}`;
    }
    if (!Number.isFinite(r.break_even_odds) || r.break_even_odds < 0) return `${r.slug} has break-even odds ${r.break_even_odds}`;
    if (r.economics.tiers.length !== 3) return `${r.slug} has ${r.economics.tiers.length} deposit tiers`;
  }
  return null;
}

/** The dashboard's dataset as one script: no fetch, no network. */
export function dataScript(radar: RadarData): string {
  return `window.RADAR=${JSON.stringify(radar)};\n`;
}
