import "./base.css";
import "./site.css";
import { loadData, type StudyData } from "./data";
import { readPrefs, writePrefs } from "./prefs";
import { Playback, reducedMotion } from "./playback";
import { downloadJson } from "./export";

interface Layer {
  layer: number; n_units: number; live: number[]; cluster: number[]; sim_tri: number[];
  q_full: number; redundancy: number; n_keep: number; keep: number[]; q_dedup: number; d: number | null;
}
interface Network {
  id: string; trained: boolean; dropout: number; run: number; test_acc: number;
  epochs_run?: number; best_epoch?: number; q_full: number; d: number | null; redundancy: number | null; layers: Layer[];
}
type Data = StudyData & { tau: number; sim_scale: number; networks: Network[] };

const PREFS_KEY = "clustering-units-bench";
const SAVED = { net: "p0.5-run100", layer: 1 };
const CLAIMS_USED = ["C2", "C4", "C5"];

const status = document.querySelector<HTMLElement>("#status")!;
const errorBox = document.querySelector<HTMLElement>("#error")!;
const app = document.querySelector<HTMLElement>("#app")!;
const $ = <T extends HTMLElement>(sel: string) => document.querySelector<T>(sel)!;

const fmt = (x: number | null | undefined, d = 4) => (x === null || x === undefined ? "none" : x.toFixed(d));
const netName = (n: Network) => (n.trained ? `dropout p ${n.dropout.toFixed(1)}, run ${n.run}` : `untrained, run ${n.run}`);

function cssVar(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function simAt(L: Layer, i: number, j: number): number {
  if (i === j) return 1;
  const n = L.live.length;
  const [a, b] = i < j ? [i, j] : [j, i];
  return L.sim_tri[a * n - (a * (a + 1)) / 2 + (b - a - 1)];
}

/** Live positions in cluster order; step 2 keeps only the units the tau 0.8 deletion kept. */
function order(L: Layer, step: number): number[] {
  let pos = L.live.map((_, i) => i);
  if (step === 2) { const keep = new Set(L.keep); pos = pos.filter((i) => keep.has(L.live[i])); }
  return pos.sort((p, q) => L.cluster[p] - L.cluster[q] || L.live[p] - L.live[q]);
}

function nearCopyUnits(L: Layer, scale: number, tau: number): number {
  const n = L.live.length;
  let c = 0;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j && simAt(L, i, j) > tau * scale) { c++; break; }
  return c;
}

function drawMatrix(canvas: HTMLCanvasElement, L: Layer, step: number, data: Data): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const pos = order(L, step);
  const n = pos.length;
  const size = canvas.width;
  const cell = size / L.n_units;
  const offset = (size - cell * n) / 2;
  const [p0, p1] = [hex(cssVar("--panel")), hex(cssVar("--ramp-top"))];
  ctx.fillStyle = cssVar("--panel");
  ctx.fillRect(0, 0, size, size);
  const cut = data.tau * data.sim_scale;
  const accent = cssVar("--accent");
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const v = simAt(L, pos[r], pos[c]);
      if (step >= 1 && r !== c && v > cut) ctx.fillStyle = accent;
      else {
        const t = Math.sqrt(Math.min(1, Math.max(0, v) / cut));
        ctx.fillStyle = `rgb(${p0.map((x, k) => Math.round(x + (p1[k] - x) * t)).join(",")})`;
      }
      ctx.fillRect(offset + c * cell, offset + r * cell, Math.ceil(cell), Math.ceil(cell));
    }
  }
  ctx.strokeStyle = cssVar("--muted");
  ctx.globalAlpha = 0.45;
  ctx.lineWidth = 1;
  for (let k = 1; k < n; k++) {
    if (L.cluster[pos[k]] !== L.cluster[pos[k - 1]]) {
      const x = offset + k * cell;
      ctx.beginPath(); ctx.moveTo(x, offset); ctx.lineTo(x, offset + n * cell); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(offset, x); ctx.lineTo(offset + n * cell, x); ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;
}

function hex(v: string): number[] {
  const s = v.replace("#", "");
  return [0, 2, 4].map((i) => parseInt(s.slice(i, i + 2), 16));
}

function pairs(dl: HTMLElement, rows: [string, string][]): void {
  dl.replaceChildren(...rows.flatMap(([k, v]) => {
    const dt = document.createElement("dt"); dt.textContent = k;
    const dd = document.createElement("dd"); dd.textContent = v;
    return [dt, dd];
  }));
}

function layerRows(n: Network, L: Layer, data: Data): [string, string][] {
  const copies = nearCopyUnits(L, data.sim_scale, data.tau);
  return [
    ["Setting", netName(n)],
    ["Live units", `${L.live.length} of ${L.n_units}`],
    ["Units with a near-copy above 0.8", `${copies} of ${L.live.length} (${fmt(L.redundancy, 3)})`],
    ["Units kept after deletion", `${L.n_keep} of ${L.live.length}`],
    ["Q* full matrix", fmt(L.q_full)],
    ["Q* after deleting near-copies", fmt(L.q_dedup)],
    ["D for this layer", n.trained ? fmt(L.d) : "not scored for untrained networks"],
    ["Test accuracy", fmt(n.test_acc)],
  ];
}

function render(raw: StudyData): void {
  const data = raw as Data;
  const nets = data.networks;
  const byId = new Map(nets.map((n) => [n.id, n]));
  const prefs = readPrefs(PREFS_KEY, { net: SAVED.net, layer: SAVED.layer, compare: "p0.0-run100", step: 1 });
  const state = {
    net: byId.has(prefs.net) ? prefs.net : SAVED.net,
    layer: prefs.layer === 2 ? 2 : 1,
    compare: byId.has(prefs.compare) ? prefs.compare : "p0.0-run100",
    step: [0, 1, 2].includes(prefs.step) ? prefs.step : 1,
  };

  const pick = $<HTMLSelectElement>("#pick");
  const compare = $<HTMLSelectElement>("#compare");
  for (const sel of [pick, compare]) {
    sel.replaceChildren(...nets.map((n) => new Option(netName(n), n.id)));
  }
  const bench = $<HTMLCanvasElement>("#bench-matrix");
  const hero = $<HTMLCanvasElement>("#hero-matrix");
  const heroNet = byId.get(SAVED.net)!;
  const heroLayer = heroNet.layers[SAVED.layer - 1];

  const walkText = ["full matrix, every live unit", "near-copy pairs marked in red", "near-copies removed, kept units only"];

  function update(): void {
    const n = byId.get(state.net)!;
    const L = n.layers[state.layer - 1];
    pick.value = state.net;
    compare.value = state.compare;
    document.querySelectorAll<HTMLButtonElement>("[data-layer]").forEach((b) => b.setAttribute("aria-pressed", String(Number(b.dataset.layer) === state.layer)));
    document.querySelectorAll<HTMLButtonElement>("[data-step]").forEach((b) => b.setAttribute("aria-pressed", String(Number(b.dataset.step) === state.step)));
    drawMatrix(bench, L, state.step, data);
    const shown = order(L, state.step).length;
    bench.setAttribute("aria-label", `Similarity matrix, ${netName(n)}, layer ${state.layer}, ${walkText[state.step]}, ${shown} units shown`);
    $("#walk-caption").textContent = `${netName(n)}, layer ${state.layer}: ${walkText[state.step]} (${shown} units).`;
    $("#ev-name").textContent = `${netName(n)}, layer ${state.layer}`;
    pairs($("#evidence"), layerRows(n, L, data));
    const c = byId.get(state.compare)!;
    pairs($("#compare-sheet"), layerRows(c, c.layers[state.layer - 1], data));
    drawChart(data, state.net);
    writePrefs(PREFS_KEY, state);
  }

  pick.addEventListener("change", () => { state.net = pick.value; update(); });
  compare.addEventListener("change", () => { state.compare = compare.value; update(); });
  document.querySelectorAll<HTMLButtonElement>("[data-layer]").forEach((b) => b.addEventListener("click", () => { state.layer = Number(b.dataset.layer); update(); }));
  document.querySelectorAll<HTMLButtonElement>("[data-step]").forEach((b) => b.addEventListener("click", () => { playback.pause(); state.step = Number(b.dataset.step); update(); }));

  const playBtn = $<HTMLButtonElement>("#play");
  const playState = $("#playstate");
  const playback = new Playback(3, 1200, (i) => { state.step = i; update(); }, (s) => {
    playState.textContent = s === "playing" ? "playing" : s === "done" ? "done" : "paused";
    playBtn.textContent = s === "playing" ? "Pause" : "Play";
  });
  playBtn.addEventListener("click", () => {
    if (playBtn.textContent === "Pause") playback.pause();
    else { playback.reset(); playback.play(); }
  });
  const syncMotion = () => { playBtn.hidden = reducedMotion.matches; };
  reducedMotion.addEventListener("change", syncMotion);
  syncMotion();

  $("#open-saved").addEventListener("click", () => {
    state.net = SAVED.net; state.layer = SAVED.layer; state.step = 1; update();
    $("#bench").scrollIntoView({ behavior: reducedMotion.matches ? "auto" : "smooth" });
    pick.focus({ preventScroll: true });
  });

  $("#export").addEventListener("click", () => {
    const n = byId.get(state.net)!;
    const c = byId.get(state.compare)!;
    const card = (x: Network) => {
      const L = x.layers[state.layer - 1];
      return { network: x.id, layer: state.layer, live: L.live, sim_tri: L.sim_tri, near_copy_units: nearCopyUnits(L, data.sim_scale, data.tau),
        redundancy: L.redundancy, n_keep: L.n_keep, q_full: L.q_full, q_dedup: L.q_dedup, d: L.d, test_acc: x.test_acc };
    };
    const file = `clustering-units-case-${n.id}-vs-${c.id}-layer${state.layer}.json`;
    downloadJson(file, { kind: "layer case card", tau: data.tau, sim_scale: data.sim_scale, case: card(n), compare: card(c) }, data, CLAIMS_USED);
    $("#export-status").textContent = `Saved ${file}`;
  });

  drawMatrix(hero, heroLayer, 1, data);
  hero.setAttribute("aria-label", `Similarity matrix, ${netName(heroNet)}, layer ${SAVED.layer}: ${nearCopyUnits(heroLayer, data.sim_scale, data.tau)} of ${heroLayer.live.length} live units have a near-copy above 0.8`);
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { drawMatrix(hero, heroLayer, 1, data); update(); });
  update();
}

const SVG = "http://www.w3.org/2000/svg";
function el(tag: string, attrs: Record<string, string | number>, text?: string): SVGElement {
  const e = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  if (text) e.textContent = text;
  return e;
}

function drawChart(data: Data, selected: string): void {
  const svg = document.querySelector<SVGSVGElement>("#d-chart")!;
  const trained = data.networks.filter((n) => n.trained && n.d !== null);
  const ds = trained.map((n) => n.d as number);
  const lo = Math.min(0, ...ds), hi = Math.max(...ds);
  const x = (v: number) => 110 + ((v - lo) / (hi - lo)) * 500;
  const rows: [number, string][] = [[0, "p 0.0"], [0.5, "p 0.5"]];
  svg.replaceChildren();
  svg.append(el("line", { x1: x(0), x2: x(0), y1: 20, y2: 130, class: "zero" }));
  svg.append(el("text", { x: x(0), y: 150, class: "tick", "text-anchor": "middle" }, "0"));
  svg.append(el("text", { x: x(hi), y: 150, class: "tick", "text-anchor": "end" }, `D ${hi.toFixed(3)}`));
  rows.forEach(([p, label], k) => {
    const y = 50 + k * 55;
    svg.append(el("text", { x: 10, y: y + 5, class: "row-label" }, label));
    svg.append(el("line", { x1: 110, x2: 610, y1: y, y2: y, class: "grid" }));
    for (const n of trained.filter((t) => t.dropout === p)) {
      const dot = el("circle", { cx: x(n.d as number), cy: y, r: n.id === selected ? 7 : 5, class: n.id === selected ? "dot selected" : "dot" });
      dot.append(el("title", {}, `${netName(n)}: D ${fmt(n.d)}`));
      svg.append(dot);
    }
  });
}

async function start(): Promise<void> {
  status.setAttribute("aria-busy", "true");
  status.textContent = "Loading saved results";
  status.hidden = false;
  errorBox.hidden = true;
  try {
    const data = await loadData();
    if (!Array.isArray((data as Data).networks)) throw new Error("unexpected data shape");
    render(data);
    app.hidden = false;
    app.setAttribute("data-ready", "");
    status.setAttribute("aria-busy", "false");
    status.textContent = "Saved results loaded";
    status.classList.add("done");
  } catch {
    status.setAttribute("aria-busy", "false");
    status.textContent = "";
    errorBox.hidden = false;
  }
}

document.querySelector("#retry")!.addEventListener("click", () => void start());
void start();
