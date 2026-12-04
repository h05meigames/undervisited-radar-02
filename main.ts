// Undervisited Radar — rank the next Roblox breakout (v1).
// Reads one snapshot from MAKEFUN_INPUT_DIR/<id>.in, writes {"ranked": [...]}
// to MAKEFUN_OUTPUT_DIR/<id>.out. Node 22, stdlib only, deterministic.
//
// v1: rank eligible games by pure exponential projection of their recent
// daily level, with the list length set by the platform's week kind.
// Known weakness (kept for the record, fixed in v2): a one-day spike or a
// flat new launch can project huge, and quiet weeks are ranked badly,
// because projection alone cannot tell a steady grower from a spike.
import fs from "node:fs";
import path from "node:path";

const IN_DIR = process.env.MAKEFUN_INPUT_DIR || "/input";
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || "/output";

function failEmpty(outPath) {
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, JSON.stringify({ ranked: [] }));
}

function main() {
  let files = [];
  try { files = fs.readdirSync(IN_DIR).filter((f) => f.endsWith(".in")); } catch { /* no input dir */ }
  if (files.length === 0) return; // nothing to answer; grader mounts one case
  const inFile = path.join(IN_DIR, files[0]);
  const id = files[0].replace(/\.in$/, "");
  const outPath = path.join(OUT_DIR, `${id}.out`);
  let snap;
  try {
    snap = JSON.parse(fs.readFileSync(inFile, "utf8"));
  } catch {
    failEmpty(outPath);
    return;
  }
  const games = Array.isArray(snap?.games) ? snap.games : [];
  if (games.length === 0) { failEmpty(outPath); return; }

  const stats = games.map((g) => gameStats(g));
  // Week kind from the platform-wide median daily slope.
  const slopes = stats.map((s) => s.slope).sort((a, b) => a - b);
  const medSlope = slopes[Math.floor(slopes.length / 2)];
  const kind = medSlope < -0.008 ? "none" : medSlope > 0.022 ? "viral" : medSlope > 0.005 ? "normal" : "quiet";
  const listLen = { none: 0, quiet: 2, normal: 5, viral: 10 }[kind];
  if (listLen === 0) { failEmpty(outPath); return; }

  const ranked = stats
    .filter((s) => s.eligible)
    .sort((a, b) => b.projection - a.projection)
    .slice(0, listLen)
    .map((s) => s.id);

  fs.mkdirSync(OUT_DIR, { recursive: true });
  fs.writeFileSync(outPath, JSON.stringify({ ranked }));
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
  const d = Array.isArray(g.daily_visits) ? g.daily_visits.map(Number) : [];
  const n = d.length || 1;
  const { slope, r2 } = logLin(d.length ? d : [0]);
  const last3 = d.length >= 3 ? (d[n - 1] + d[n - 2] + d[n - 3]) / 3 : (d.reduce((a, b) => a + b, 0) / n);
  // Exponential projection: recent level grown 30 days at the fitted slope,
  // discounted by how well the log-linear fit holds (R^2) — a steep slope
  // from two noisy days should not outrank a steadier climb.
  const gr = Math.min(Math.max(slope, 0) * (0.3 + 0.7 * r2), 0.15);
  const future = gr > 0.001 ? last3 * ((Math.exp(gr * 30) - 1) / gr) : last3 * 30;
  return {
    id: g.id,
    eligible: typeof g.visits === "number" && g.visits < 25000,
    slope,
    r2,
    projection: (typeof g.visits === "number" ? g.visits : 0) + future,
  };
}

main();
