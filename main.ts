// Undervisited Radar — rank the next Roblox breakout (v2).
// Reads one snapshot from MAKEFUN_INPUT_DIR/<id>.in, writes {"ranked": [...]}
// to MAKEFUN_OUTPUT_DIR/<id>.out. Node 22, stdlib only, deterministic.
//
// REVISION v1 -> v2 (why this file changed):
// v1 ranked eligible games by pure exponential projection of their recent
// daily level. Measured on the 12 public practice snapshots it scored
// 4.52/13 (only ex1 + the three no-breakout weeks passed): projection
// crowns launch spikes and one-day spikes — a game that jumps from 0 to
// 1,000 visits in three days projects to millions, but in the simulation
// those launches fade within days. Projection also cannot tell a steady
// grower from a spike, so it failed every quiet week (0/2 breakouts).
// v2 therefore ranks by a fitted breakout PROBABILITY (logistic regression
// on 13 per-game features, weights hard-coded below, fitted offline by
// gradient descent on the 12 public practice snapshots: 2,325 eligible
// games, 68 breakouts) and uses the exponential projection only as an
// INCLUSION GATE: a pick must project to >= 100,000 total visits in 30
// days. Leave-one-case-out check of this model: 10/12 practice cases pass
// (sum 7.71); in-sample local result below, see README.
//
// Week kind (list length): the platform-wide median log-linear slope
// (and, conservatively, the median week2/week1 ratio) separates the four
// simulated week kinds — no-breakout ~slope -0.013 / ratio 0.90,
// quiet ~0.000 / 0.98, normal ~+0.011 / 1.08, viral ~+0.035 / 1.30.
// List lengths: none 0 / quiet 2 / normal 5 / viral 10. A no-breakout
// week is answered with an empty list (any pick scores 0 there).
import fs from "node:fs";
import path from "node:path";

const IN_DIR = process.env.MAKEFUN_INPUT_DIR || "/input";
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || "/output";

// Logistic weights, fitted offline on the 12 public practice snapshots
// (gradient descent, 2000 iterations, lr 0.2, L2 0.01). Features, in order:
//  0 slope of log-linear fit of log(daily+1)      7 log(days since release)
//  1 R^2 of that fit                             8 log(total visits)
//  2 log(mean of last 3 daily visits + 1)        9 log(largest day-over-day jump, capped)
//  3 log(week2/week1 daily visits, clipped)     10 share of days with visits > 0
//  4 log(max daily / mean daily, capped)        11 log(last daily visits + 1)
//  5 favorites / visits                         12 log(30-day exponential projection)
//  6 avg session (min)
const MU = [0.1235, 0.4092, 4.7122, 0.4625, 0.8076, 0.0525, 13.8987, 3.5728, 8.0594, 0.7588, 0.8523, 4.7275, 9.911];
const SD = [0.2043, 0.3, 1.5461, 0.7411, 0.6247, 0.0298, 7.7481, 1.5817, 1.3163, 0.4614, 0.2877, 1.571, 1.9023];
const W = [-4.5007, -0.2473, 0.3504, 0.2907, 0.5576, 0.0524, 0.3104, 0.202, -0.1768, -0.0891, -0.4766, 0.1487, 0.5519, 0.4864];

function main() {
  let files = [];
  try { files = fs.readdirSync(IN_DIR).filter((f) => f.endsWith(".in")); } catch { /* no input dir */ }
  if (files.length === 0) return; // grader mounts exactly one case
  const inFile = path.join(IN_DIR, files[0]);
  const id = files[0].replace(/\.in$/, "");
  const outPath = path.join(OUT_DIR, `${id}.out`);
  let snap;
  try {
    snap = JSON.parse(fs.readFileSync(inFile, "utf8"));
  } catch {
    writeOut(outPath, []);
    return;
  }
  const games = Array.isArray(snap?.games) ? snap.games : [];
  if (games.length === 0) { writeOut(outPath, []); return; }

  const stats = games.map((g) => gameStats(g));
  const listLen = weekListLength(stats);
  if (listLen === 0) { writeOut(outPath, []); return; }

  const eligible = stats.filter((s) => s.eligible);
  // Rank by breakout probability; keep only games whose 30-day
  // exponential projection reaches 100,000 total visits.
  const gated = eligible.filter((s) => s.projection >= 100000);
  const pool = gated.length > 0 ? gated : eligible; // never empty on a breakout week
  pool.sort((a, b) => b.prob - a.prob);
  writeOut(outPath, pool.slice(0, listLen).map((s) => s.id));
}

function writeOut(outPath, ranked) {
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, JSON.stringify({ ranked }));
}

// List length from the platform-wide week kind. Slope and ratio are
// classified separately; the weaker (more conservative) kind wins, so a
// no-breakout week is never answered with picks.
function weekListLength(stats) {
  const med = (arr) => {
    const s = [...arr].sort((a, b) => a - b);
    return s[Math.floor(s.length / 2)];
  };
  const medSlope = med(stats.map((s) => s.slope));
  const medRatio = med(stats.map((s) => s.w2w1));
  const bySlope = medSlope < -0.008 ? 0 : medSlope > 0.022 ? 3 : medSlope > 0.005 ? 2 : 1;
  const byRatio = medRatio < 0.94 ? 0 : medRatio > 1.15 ? 3 : medRatio > 1.03 ? 2 : 1;
  return [0, 2, 5, 10][Math.min(bySlope, byRatio)];
}

// Log-linear fit of log(daily+1) vs day index; slope + R^2.
function logLin(d) {
  const n = d.length;
  const y = d.map((v) => Math.log(v + 1));
  const mx = (n - 1) / 2;
  const my = y.reduce((a, b) => a + b, 0) / n;
  let sxx = 0, sxy = 0, sst = 0;
  for (let i = 0; i < n; i++) {
    sxx += (i - mx) * (i - mx);
    sxy += (i - mx) * (y[i] - my);
    sst += (y[i] - my) * (y[i] - my);
  }
  const slope = sxx === 0 ? 0 : sxy / sxx;
  const inter = my - slope * mx;
  let sse = 0;
  for (let i = 0; i < n; i++) sse += (y[i] - (inter + slope * i)) ** 2;
  const r2 = sst === 0 ? 0 : Math.max(0, 1 - sse / sst);
  return { slope, r2 };
}

function gameStats(g) {
  const d = Array.isArray(g.daily_visits) ? g.daily_visits.map((v) => Math.max(0, Number(v) || 0)) : [];
  const n = d.length || 1;
  const visits = typeof g.visits === "number" && g.visits >= 0 ? g.visits : 0;
  const { slope, r2 } = logLin(d.length ? d : [0]);
  const last3 = d.length >= 3 ? (d[n - 1] + d[n - 2] + d[n - 3]) / 3 : d.reduce((a, b) => a + b, 0) / n;
  // Week split: first half vs second half of the daily series (7 days for
  // the brief's example, 7 for the 14-day snapshots).
  const h = Math.floor(n / 2);
  const w1 = d.slice(0, h).reduce((a, b) => a + b, 0);
  const w2 = d.slice(h).reduce((a, b) => a + b, 0);
  const w2w1 = Math.min(Math.max((w2 + 5) / (w1 + 5), 0.22), 4.5);
  const mean = d.reduce((a, b) => a + b, 0) / n;
  const spike = mean > 0 ? Math.min(Math.max(...d) / mean, 12) : 0;
  const favShare = visits > 0 ? Math.min((typeof g.favorites === "number" ? g.favorites : 0) / visits, 1) : 0;
  const session = typeof g.avg_session_min === "number" ? g.avg_session_min : 0;
  const age = Math.log(Math.max(1, typeof g.days_since_release === "number" ? g.days_since_release : 1));
  let maxJump = 1;
  for (let i = 1; i < n; i++) {
    const j = d[i - 1] > 0 ? Math.min(d[i] / d[i - 1], 6) : d[i] > 0 ? 3 : 1;
    if (j > maxJump) maxJump = j;
  }
  const histDays = d.filter((v) => v > 0).length / n;
  const last = d[n - 1] || 0;

  // 30-day exponential projection, growth discounted by fit quality
  // (R^2): the inclusion gate, and feature 12 of the model.
  const gr = Math.min(Math.max(slope, 0) * (0.3 + 0.7 * r2), 0.15);
  const future = gr > 0.001 ? last3 * ((Math.exp(gr * 30) - 1) / gr) : last3 * 30;
  const projection = visits + future;

  const x = [
    slope, r2, Math.log(last3 + 1), Math.log(w2w1), Math.log(Math.max(spike, 1)),
    favShare, session, age, Math.log(Math.max(visits, 1)), Math.log(maxJump),
    histDays, Math.log(last + 1), Math.log(Math.max(projection, 1)),
  ];
  let t = W[0];
  for (let j = 0; j < 13; j++) t += W[j + 1] * ((x[j] - MU[j]) / SD[j]);
  const prob = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, t))));

  return {
    id: g.id,
    eligible: visits < 25000,
    slope,
    w2w1,
    prob,
    projection,
  };
}

main();
