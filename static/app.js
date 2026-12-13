// Echo Lab front end: generate -> detect -> explore. No external libraries.
"use strict";

const $ = (id) => document.getElementById(id);
const COLORS = { echo: [215, 38, 61], other: [27, 153, 139], skipped: [154, 165, 177] };
const AGREE = "#1b998b", DISAGREE = "#f2a541", NEUTRAL = "#9aa5b1";
const fmt = (n) => (n == null ? "—" : Number(n).toLocaleString("en-US"));
const pct = (v) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);
const greg = new Intl.DateTimeFormat("en-GB", { year: "numeric", month: "short", day: "numeric", timeZone: "UTC" });
let current = null, currentKind = null, kind = "threads", machine = {};

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = r.statusText;
    try { const j = await r.json(); msg = j.detail?.[0]?.msg || j.detail || msg; } catch (_) {}
    throw new Error(msg);
  }
  return r.json();
}

function setProgress(box, p, msg, error) {
  box.hidden = false;
  box.querySelector(".bar span").style.width = `${Math.round(p * 100)}%`;
  const m = box.querySelector(".pmsg");
  m.textContent = msg;
  m.classList.toggle("error", !!error);
}

async function followJob(jobId, box, onLog) {
  let seen = 0;
  for (;;) {
    const j = await api(`/api/jobs/${jobId}`);
    setProgress(box, j.progress, j.error ? j.error : j.message, j.status === "error");
    if (onLog) for (; seen < j.log.length; seen++) onLog(j.log[seen]);
    if (j.status === "done") return j;
    if (j.status === "error") throw new Error(j.error);
    await new Promise((r) => setTimeout(r, 400));
  }
}

// ------------------------------------------------------------ step 1: generate
async function init() {
  machine = await api("/api/settings");
  $("f-style").innerHTML = machine.id_styles.map((f) => `<option value="${f}">${f}</option>`).join("");
  ["f-total", "f-maxg"].forEach((id) => $(id).addEventListener("input", estimate));
  estimate();
  const list = await refreshDatasets();
  const wanted = new URLSearchParams(location.search).get("dataset");
  const pick = list.find((d) => d.dataset === wanted) || list[0];      // reopen the latest dataset
  if (pick) selectDataset(pick.dataset, pick, pick.has_result);
}

$("kind").addEventListener("click", (e) => {
  const b = e.target.closest("button"); if (!b) return;
  kind = b.dataset.kind;
  document.querySelectorAll("#kind button").forEach((x) => x.classList.toggle("on", x === b));
  document.querySelectorAll(".only-threads").forEach((x) => (x.hidden = kind !== "threads"));
  document.querySelectorAll(".only-groups").forEach((x) => (x.hidden = kind !== "groups"));
  estimate();
});

function estimate() {
  const n = +$("f-total").value, el = $("gen-estimate");
  if (!n) { el.textContent = ""; return; }
  const disk = n * (kind === "threads" ? 95 : 370), out = n * 115, gb = (b) => (b / 1e9).toFixed(b < 1e10 ? 1 : 0);
  let text = `≈ ${gb(disk)} GB of ${kind === "threads" ? "CSV" : "Telegram JSON"} + ≈ ${gb(out)} GB of results`;
  if (machine.free_disk_bytes && (disk + out) * 1.2 > machine.free_disk_bytes * 0.9)
    text += ` — note: may not fit your free disk (${gb(machine.free_disk_bytes)} GB)`;
  el.textContent = text;
  el.style.color = text.includes("note") ? "var(--red)" : "";
}

let datasetsList = [];
async function refreshDatasets() {
  datasetsList = await api("/api/datasets");
  renderDatasets();
  return datasetsList;
}

function renderDatasets() {
  const total = datasetsList.reduce((s, d) => s + (d.disk_mb || 0), 0);
  $("saved-total").textContent = datasetsList.length
    ? `${datasetsList.length} dataset${datasetsList.length > 1 ? "s" : ""} · ${total >= 1000 ? (total / 1000).toFixed(1) + " GB" : total.toFixed(0) + " MB"} on disk` : "";
  if (!datasetsList.length) { $("saved-list").innerHTML = `<p class="muted">No datasets yet — generate one above.</p>`; return; }
  $("saved-list").innerHTML = datasetsList.map((d) => `
    <div class="ds-row${d.dataset === current ? " active" : ""}" data-name="${d.dataset}">
      <div>
        <div class="t">${d.created}<span class="badge${d.has_result ? "" : " no"}">${d.has_result ? "detected" : "not detected"}</span></div>
        <div class="d">${d.kind === "threads" ? "reply threads" : "chat groups"} · ${fmt(d.messages)} messages · ${fmt(d.units)} ${d.unit} · ${d.disk_mb >= 1000 ? (d.disk_mb / 1000).toFixed(1) + " GB" : d.disk_mb + " MB"} · seed ${d.seed}</div>
      </div>
      <div class="acts">
        <button class="open" ${d.dataset === current ? "disabled" : ""}>${d.dataset === current ? "Open now" : "Open"}</button>
        <button class="del" ${d.busy ? "disabled title='busy'" : ""}>Delete</button>
      </div>
    </div>`).join("");
}

$("saved-list").addEventListener("click", async (e) => {
  const row = e.target.closest(".ds-row"); if (!row) return;
  const d = datasetsList.find((x) => x.dataset === row.dataset.name); if (!d) return;
  if (e.target.classList.contains("open")) selectDataset(d.dataset, d, d.has_result);
  if (e.target.classList.contains("del")) {
    if (!confirm(`Delete the dataset from ${d.created} (${fmt(d.messages)} messages)? This removes its data and results.`)) return;
    try {
      await api(`/api/datasets/${d.dataset}`, { method: "DELETE" });
      if (d.dataset === current) clearSelection();
      await refreshDatasets();
    } catch (err) { alert(`Couldn't delete: ${err.message}`); }
  }
});

function clearSelection() {
  current = null;
  $("dataset-box").hidden = true;
  $("btn-detect").disabled = true;
  $("detect-note").textContent = "Generate or open a dataset first.";
  $("stats").hidden = true; $("charts").hidden = true; $("det-progress").hidden = true;
  mapView.setClusters([]); $("step-pulse").hidden = true;
}

$("btn-generate").addEventListener("click", async () => {
  const body = {
    kind, total_messages: +$("f-total").value,
    echo_rate: $("f-rate").value !== "" ? +$("f-rate").value / 100 : null,
    id_style: $("f-style").value, max_group: +$("f-maxg").value || 2000000,
    seed: $("f-seed").value !== "" ? +$("f-seed").value : null,
  };
  const box = $("gen-progress"), log = box.querySelector(".log");
  log.innerHTML = "";
  $("btn-generate").disabled = true; $("btn-detect").disabled = true; $("dataset-box").hidden = true;
  try {
    setProgress(box, 0, "Starting…");
    const { job, dataset } = await api("/api/generate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const j = await followJob(job, box, (line) => { log.insertAdjacentHTML("afterbegin", `<li>${line}</li>`); });
    await refreshDatasets();
    selectDataset(dataset, j.result, false);
  } catch (e) {
    setProgress(box, 1, e.message, true);
  } finally {
    $("btn-generate").disabled = false;
  }
});

function selectDataset(name, meta, hasResult) {
  current = name; currentKind = meta.kind;
  const b = $("dataset-box");
  b.hidden = false;
  b.innerHTML = [
    [meta.kind === "threads" ? "reply threads" : "chat groups", "kind"], [fmt(meta.messages), "messages"],
    [fmt(meta.units), meta.kind === "threads" ? "threads with 5+ messages" : "groups to judge"],
    [fmt(meta.echo_units), "echo chambers (truth)"], [meta.seed, "seed"], [`${fmt(meta.disk_mb)} MB`, "on disk"],
  ].map(([v, k]) => `<div class="chip"><b>${v}</b><span>${k}</span></div>`).join("") +
    `<div class="chip"><b><a href="/api/download/${name}/labels.csv">CSV ↓</a></b><span>true answers</span></div>`;
  $("btn-detect").disabled = false;
  $("detect-note").textContent = `Dataset ${name}`;
  $("stats").hidden = true; $("charts").hidden = true; $("det-progress").hidden = true;
  renderDatasets();
  if (hasResult) loadMap(name);
  else mapView.setClusters([]); $("step-pulse").hidden = true;
}

// ------------------------------------------------------------ step 2: detect
$("btn-detect").addEventListener("click", async () => {
  if (!current) return;
  const box = $("det-progress");
  $("btn-detect").disabled = true; $("btn-generate").disabled = true;
  try {
    setProgress(box, 0, "Starting…");
    const { job } = await api(`/api/detect/${current}?unit=${$("f-unit").value}`, { method: "POST" });
    await followJob(job, box);
    await refreshDatasets();
    await loadMap(current);
  } catch (e) {
    setProgress(box, 1, e.message, true);
  } finally {
    $("btn-detect").disabled = false; $("btn-generate").disabled = false;
  }
});

async function loadMap(name) {
  const data = await api(`/api/map/${name}`);
  const s = data.statistics, unit = s.kind === "threads" ? "threads" : "groups";
  $("stats").hidden = false;
  $("stats").innerHTML = [
    ["", fmt(s.messages), "messages"], ["", fmt(s.links), "answer links"], ["", fmt(s.clusters), unit],
    ["red", fmt(s.echo), "echo chambers"], ["gray", fmt(s.skipped), "too small to judge"],
    ["", s.accuracy != null ? pct(s.accuracy) : "—", s.judged ? `right (of ${fmt(s.judged)} with a known answer)` : "right"],
    ["", pct(s.precision), "precision"], ["", pct(s.recall), "recall"], ["", `${s.seconds}s`, "detection time"],
  ].map(([c, v, k]) => `<div class="chip ${c}"><b>${v}</b><span>${k}</span></div>`).join("") +
    ["metrics", "nodes", "reports", ...(s.kind === "groups" ? ["groups", "timeline"] : [])].map((f) =>
      `<div class="chip"><b><a href="/api/download/${name}/${f}.json">${f} ↓</a></b><span>output file</span></div>`).join("");
  $("charts").hidden = !s.by_scenario;
  if (s.by_scenario) requestAnimationFrame(() => { drawScenarios(s.by_scenario); drawHist(s.hist_echo, s.hist_other); });
  $("map-note").textContent = `Each circle is a ${s.kind === "threads" ? "reply thread" : "chat group"}; bigger = more messages. A ring = the detector disagrees with the true answer.` +
    (s.clusters > s.drawn ? ` Showing ${fmt(s.drawn)} of ${fmt(s.clusters)}: the biggest and a random sample.` : "");
  mapView.setClusters(data.clusters, s.kind);
  pulseCard(s.kind === "groups" ? data.clusters.filter((c) => !c.skipped) : []);
  const want = new URLSearchParams(location.search).get("cluster");    // ?cluster=<n> opens its report
  const c = want !== null && data.clusters.find((x) => String(x.cluster) === want);
  if (c) openModal(c, s.kind);
}

function canvasCtx(cv, h) {
  const dpr = window.devicePixelRatio || 1, w = cv.clientWidth;
  cv.width = w * dpr; cv.height = h * dpr;
  const ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
  return [ctx, w, h];
}
const ink = () => (matchMedia("(prefers-color-scheme: dark)").matches ? "#e8ecf3" : "#1b1f2a");

function drawScenarios(rows) {
  const [ctx, w, h] = canvasCtx($("c-scen"), 190);
  const n = rows.length, bh = Math.min(22, (h - 10) / n - 6), x0 = 120;
  rows.forEach((r, i) => {
    const y = 6 + i * (bh + 6), ww = (w - x0 - 50) * r.ok;
    ctx.fillStyle = ink(); ctx.font = "12px system-ui"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
    ctx.fillText(r.scenario.replace("_", " "), x0 - 8, y + bh / 2);
    const echoKind = r.scenario === "echo" || r.scenario === "ignored_dissent";
    ctx.fillStyle = echoKind ? "#d7263d" : "#1b998b"; ctx.fillRect(x0, y, ww, bh);
    ctx.fillStyle = ink(); ctx.textAlign = "left"; ctx.fillText(`${Math.round(r.ok * 100)}% · ${fmt(r.len)}`, x0 + ww + 6, y + bh / 2);
  });
}

function drawHist(he, ho) {
  const [ctx, w, h] = canvasCtx($("c-hist"), 190);
  const max = Math.max(1, ...he, ...ho), bw = (w - 20) / 20;
  for (let i = 0; i < 20; i++) {
    const x = 10 + i * bw;
    [[ho[i], "rgba(27,153,139,.75)", 0], [he[i], "rgba(215,38,61,.75)", bw / 2]].forEach(([v, col, off]) => {
      const bhh = (h - 30) * Math.sqrt(v / max);
      ctx.fillStyle = col; ctx.fillRect(x + off, h - 18 - bhh, bw / 2 - 1, bhh);
    });
  }
  ctx.fillStyle = "#9aa5b1"; ctx.font = "11px system-ui"; ctx.textAlign = "left";
  ctx.fillText("score 0", 10, h - 4); ctx.textAlign = "right"; ctx.fillText("1", w - 10, h - 4);
  ctx.textAlign = "center"; ctx.fillText("0.5 = the line between yes and no (height: square root of the count)", w / 2, h - 4);
}

// ------------------------------------------------------------ step 3: the map
const rgba = (c, a) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
function verdictOf(c) { return c.skipped ? "skipped" : c.is_echo_chamber ? "echo" : "other"; }

class MapView {
  constructor(canvas) {
    this.c = canvas; this.ctx = canvas.getContext("2d");
    this.items = []; this.view = { s: 1, x: 0, y: 0 }; this.hover = null; this.userMoved = false; this.drag = null;
    new ResizeObserver(() => this.resize()).observe(canvas);
    canvas.addEventListener("wheel", (e) => { e.preventDefault(); this.zoomAt(e.offsetX, e.offsetY, Math.exp(-e.deltaY * 0.0015)); }, { passive: false });
    canvas.addEventListener("mousedown", (e) => { this.drag = { x: e.offsetX, y: e.offsetY, vx: this.view.x, vy: this.view.y, moved: false }; });
    window.addEventListener("mouseup", (e) => {
      if (this.drag && !this.drag.moved && e.target === canvas) this.click(e.offsetX, e.offsetY);
      this.drag = null; canvas.classList.remove("dragging");
    });
    canvas.addEventListener("mousemove", (e) => this.move(e));
    canvas.addEventListener("mouseleave", () => { this.hover = null; $("tooltip").hidden = true; this.draw(); });
  }

  setClusters(items, k) {
    this.kind = k; this.userMoved = false;
    this.items = items.map((c) => ({ ...c, verdict: verdictOf(c) }));
    $("map-empty").hidden = this.items.length > 0;
    this.layout(); this.fit();
  }

  layout() {
    // biggest in the middle, then outward on a sunflower spiral, pushed apart until no overlaps
    const order = [...this.items].sort((a, b) => b.node_count - a.node_count);
    order.forEach((c) => { c.R = 5 + 9 * Math.pow(Math.log10(Math.max(c.node_count, 1)), 1.35); });
    const golden = Math.PI * (3 - Math.sqrt(5));
    let rad = 0;
    order.forEach((c, i) => {
      rad = Math.max(rad, Math.sqrt(i) * 16);
      c.x = Math.cos(i * golden) * rad; c.y = Math.sin(i * golden) * rad;
    });
    for (let it = 0; it < 60; it++) {           // a few relaxation passes on a grid
      const cell = 2 * (order[0]?.R || 10) + 4, grid = new Map();
      for (const c of order) { const k = `${Math.floor(c.x / cell)},${Math.floor(c.y / cell)}`; (grid.get(k) || grid.set(k, []).get(k)).push(c); }
      let moved = 0;
      for (const c of order) {
        const gx = Math.floor(c.x / cell), gy = Math.floor(c.y / cell);
        for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) {
          for (const d of grid.get(`${gx + dx},${gy + dy}`) || []) {
            if (d === c) continue;
            const vx = c.x - d.x, vy = c.y - d.y, dist = Math.hypot(vx, vy) || 0.01, need = c.R + d.R + 2;
            if (dist < need) { const p = (need - dist) / 2; c.x += vx / dist * p; c.y += vy / dist * p; d.x -= vx / dist * p; d.y -= vy / dist * p; moved++; }
          }
        }
      }
      if (!moved) break;
    }
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const c of order) { x0 = Math.min(x0, c.x - c.R); y0 = Math.min(y0, c.y - c.R); x1 = Math.max(x1, c.x + c.R); y1 = Math.max(y1, c.y + c.R); }
    this.bounds = order.length ? { x0, y0, w: x1 - x0, h: y1 - y0 } : null;
  }

  resize() {
    const dpr = window.devicePixelRatio || 1, r = this.c.getBoundingClientRect();
    this.c.width = r.width * dpr; this.c.height = r.height * dpr;
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.w = r.width; this.h = r.height;
    if (!this.userMoved) this.fit(); else this.draw();
  }

  fit() {
    if (!this.bounds || !this.w) { this.draw(); return; }
    const s = Math.min(this.w / (this.bounds.w + 40), this.h / (this.bounds.h + 40), 4);
    this.view = { s, x: (this.w - this.bounds.w * s) / 2 - this.bounds.x0 * s, y: (this.h - this.bounds.h * s) / 2 - this.bounds.y0 * s };
    this.draw();
  }

  zoomAt(px, py, f) {
    this.userMoved = true;
    const v = this.view, s = Math.min(Math.max(v.s * f, 0.02), 60);
    v.x = px - (px - v.x) * (s / v.s); v.y = py - (py - v.y) * (s / v.s); v.s = s;
    this.draw();
  }

  pick(px, py) {
    const x = (px - this.view.x) / this.view.s, y = (py - this.view.y) / this.view.s;
    for (const c of this.items) if ((x - c.x) ** 2 + (y - c.y) ** 2 <= c.R * c.R) return c;
    return null;
  }

  move(e) {
    if (this.drag) {
      const dx = e.offsetX - this.drag.x, dy = e.offsetY - this.drag.y;
      if (Math.abs(dx) + Math.abs(dy) > 3) { this.drag.moved = true; this.userMoved = true; this.c.classList.add("dragging"); }
      this.view.x = this.drag.vx + dx; this.view.y = this.drag.vy + dy;
      this.draw(); return;
    }
    const c = this.pick(e.offsetX, e.offsetY);
    this.hover = c; this.c.classList.toggle("pointer", !!c);
    const tip = $("tooltip");
    if (c) {
      const name = this.kind === "groups" ? (c.name || c.group_id) : `Thread ${c.cluster}`;
      const verdict = { echo: "echo chamber", other: "not an echo chamber", skipped: "too small to judge" }[c.verdict];
      let html = `<b>${name}</b> · ${verdict}<br>${fmt(c.node_count)} messages`;
      if (this.kind === "groups" && c.members) html += ` · ${fmt(c.members)} members`;
      if (!c.skipped) html += `<br>score ${c.echo_chamber_score?.toFixed(3)} · agreeing answers ${pct(c.AAR)}`;
      if (c.is_echo != null) html += `<br>truth: ${c.is_echo ? "echo chamber" : "not"} (${c.scenario.replace("_", " ")})`;
      html += `<span class="hint2">Click for the details${c.has_tree ? " and the reply tree" : ""}</span>`;
      tip.classList.remove("report"); tip.innerHTML = html; tip.hidden = false;
      let x = e.offsetX + 16, y = e.offsetY + 16;
      if (x + tip.offsetWidth > this.w - 6) x = Math.max(6, e.offsetX - tip.offsetWidth - 16);
      if (y + tip.offsetHeight > this.h - 6) y = Math.max(6, this.h - tip.offsetHeight - 6);
      tip.style.left = `${x}px`; tip.style.top = `${y}px`;
    } else tip.hidden = true;
    this.draw();
  }

  click(px, py) { const c = this.pick(px, py); if (c) openModal(c, this.kind); }

  draw() {
    const ctx = this.ctx; if (!ctx || !this.w) return;
    ctx.clearRect(0, 0, this.w, this.h);
    const v = this.view;
    ctx.save(); ctx.translate(v.x, v.y); ctx.scale(v.s, v.s);
    const dark = matchMedia("(prefers-color-scheme: dark)").matches;
    for (const c of this.items) {
      const col = COLORS[c.verdict], hot = this.hover === c;
      const a = c.skipped ? 0.45 : 0.35 + 0.6 * Math.abs((c.echo_chamber_score ?? 0.5) - 0.5) * 2;
      ctx.beginPath(); ctx.arc(c.x, c.y, c.R, 0, Math.PI * 2);
      ctx.fillStyle = rgba(col, hot ? 1 : a); ctx.fill();
      const wrong = c.is_echo != null && !c.skipped && c.is_echo !== c.is_echo_chamber;
      if (wrong || hot) {
        ctx.lineWidth = (hot ? 2.5 : 2) / v.s; ctx.strokeStyle = wrong ? (dark ? "#fff" : "#1b1f2a") : rgba(col, 1); ctx.stroke();
      }
      if (c.has_tree && c.R * v.s > 9) {        // a small mark: a drawing is available
        ctx.beginPath(); ctx.arc(c.x, c.y, Math.max(1.2, c.R * 0.18), 0, Math.PI * 2);
        ctx.fillStyle = dark ? "rgba(255,255,255,.85)" : "rgba(255,255,255,.95)"; ctx.fill();
      }
      const fs = Math.min(14, c.R * 0.42);
      if (this.kind === "groups" && fs * v.s >= 9 && c.R * v.s > 34) {
        ctx.fillStyle = "#fff"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.font = `600 ${fs}px -apple-system, system-ui, sans-serif`;
        ctx.fillText(fmt(c.node_count), c.x, c.y);
      }
    }
    ctx.restore();
  }
}

const mapView = new MapView($("map"));
window.mapView = mapView;
$("btn-fit").addEventListener("click", () => { mapView.userMoved = false; mapView.fit(); });
$("btn-zoom-in").addEventListener("click", () => mapView.zoomAt(mapView.w / 2, mapView.h / 2, 1.4));
$("btn-zoom-out").addEventListener("click", () => mapView.zoomAt(mapView.w / 2, mapView.h / 2, 1 / 1.4));
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => mapView.draw());

// ------------------------------------------------------------ details pop-up
const METRICS = [
  ["node_count", "messages", 0], ["edge_count", "answer links", 0], ["diameter", "longest answer chain", 0],
  ["centrality", "", 3], ["AAR", "answers that agree", 3], ["RAB", "", 3],
  ["EI", "positive answers", 3], ["entropy", "mix of strong / mild answers", 3], ["homophily_index", "strong answers", 3],
  ["depth_reinforcement", "agreement grows deeper", 3], ["branch_propagation", "agreement passed on", 3],
  ["tree_polarization", "spread of agreement", 3], ["echo_chamber_score", "echo score (model)", 3],
];

// ------------------------------------------------------------ step 4: the pulse of one chat group
const PULSE_TEXT = {
  title: "Echo intensity over time",
  min: 0, max: 1, base: 0.5,
  up: "certainly an echo chamber", mid: "the model's decision line", down: "certainly not",
  note: "Each point is the model's echo score for that moment: the group's own measures, with the agreement polarity of the answers written then. Above the line the group talked like an echo chamber. Faint straight stretches are times with no messages.",
};
function pulseFor(el, cluster) {
  Pulse.mount(el, { ...PULSE_TEXT,
    url: (u) => `/api/timeline/${encodeURIComponent(current)}/${cluster}${u ? `?unit=${u}` : ""}` });
}
const escHtml = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
function pulseCard(groups) {
  const sel = $("pulse-group");
  const list = [...groups].sort((a, b) => (b.is_echo_chamber - a.is_echo_chamber) || (b.node_count - a.node_count));
  $("step-pulse").hidden = !list.length;
  sel.innerHTML = list.map((c) => `<option value="${c.cluster}">${escHtml(c.name || "Group")} · ${escHtml(c.group_id)} · ${c.is_echo_chamber ? "echo chamber" : "not an echo chamber"} · ${fmt(c.node_count)} messages</option>`).join("");
  sel.onchange = () => pulseFor($("pulse-main"), sel.value);
  if (list.length) pulseFor($("pulse-main"), list[0].cluster);
}

async function openModal(c, k) {
  const label = { echo: "Echo chamber", other: "Not an echo chamber", skipped: "Too small to judge" }[c.verdict];
  $("m-pill").textContent = label; $("m-pill").className = `pill ${{ echo: "red", other: "green", skipped: "gray" }[c.verdict]}`;
  $("m-title").textContent = k === "groups" ? `${c.name || "Group"} · ${c.group_id}` : `Thread ${c.cluster}`;
  const facts = [[fmt(c.node_count), "messages"]];
  if (k === "groups") facts.push([fmt(c.members), "members"]);
  if (c.root) facts.push([c.root, "first message id"]);
  if (k === "groups" && c.timeline?.t0) facts.push([`${greg.format(c.timeline.t0 * 1000)} → ${greg.format(c.timeline.t1 * 1000)}`, "period"]);
  if (c.is_echo != null) {
    const ok = c.skipped ? "" : c.is_echo === c.is_echo_chamber ? `<span class="ok">✓ match</span>` : `<span class="bad">✗ differs</span>`;
    facts.push([`${c.is_echo ? "echo chamber" : "not an echo chamber"} ${ok}`, `generator's truth (${c.scenario.replace("_", " ")})`]);
  }
  $("m-facts").innerHTML = facts.map(([b, s]) => `<div><b>${b}</b><span>${s}</span></div>`).join("");
  $("m-metrics").innerHTML = c.skipped ? `<div><b>—</b><span>too small: no measures</span></div>` :
    METRICS.map(([key, lab0, d]) => [key, lab0 || ({ centrality: k === "groups" ? "most active member's share" : "replies straight to the first message",
      RAB: k === "groups" ? "first answers in a conversation that agree" : "direct replies that agree" })[key], d]).map(([key, lab, d]) => `<div><b>${c[key] == null ? "—" : d ? Number(c[key]).toFixed(d) : fmt(c[key])}</b><span>${lab}</span></div>`).join("");
  $("m-report").hidden = !c.report;
  $("m-report").textContent = c.report || "";
  $("m-visual").innerHTML = "";
  $("m-pulse").innerHTML = "";
  $("modal").hidden = false;
  if (k === "groups" && !c.skipped) {
    pulseFor($("m-pulse"), c.cluster);
  }
  if (c.has_tree) {
    $("m-visual").innerHTML = `<div class="section-title">The reply tree: <i class="dot navy"></i>first message · <i class="dot green"></i>agrees · <i class="dot amber"></i>disagrees · <i class="dot gray"></i>no clear phrase (hover a dot)</div><canvas id="m-canvas"></canvas><div class="msgs" id="m-msgs"></div>`;
    try { const rows = await api(`/api/tree/${current}/${c.cluster}`); drawTree(rows); } catch (_) { $("m-visual").innerHTML = ""; }
  }
}

function drawTree(rows) {
  const cv = $("m-canvas"), [ctx, w, h] = canvasCtx(cv, 300);
  const byId = new Map(rows.map((r) => [r.id, { ...r, kids: [] }]));
  const roots = [];
  for (const r of byId.values()) { const p = r.parent && byId.get(r.parent); if (p && p !== r) p.kids.push(r); else roots.push(r); }
  let leaf = 0, maxD = 0;
  const place = (node, depth, seen) => {
    if (seen.has(node)) return; seen.add(node);
    node.depth = depth; maxD = Math.max(maxD, depth);
    if (!node.kids.length) { node.pos = leaf++; return; }
    node.kids.forEach((k) => place(k, depth + 1, seen));
    node.pos = node.kids.reduce((s, k) => s + (k.pos ?? 0), 0) / node.kids.length;
  };
  const seen = new Set(); roots.forEach((r) => place(r, 0, seen));
  const X = (p) => 16 + (w - 32) * (leaf > 1 ? p / (leaf - 1) : 0.5), Y = (d) => 18 + (h - 36) * (maxD ? d / maxD : 0);
  const r = Math.max(2.5, Math.min(7, (w - 32) / Math.max(leaf, 1) / 2.4));
  ctx.strokeStyle = "rgba(154,165,177,.7)"; ctx.lineWidth = 1;
  for (const n of byId.values()) for (const k of n.kids) { ctx.beginPath(); ctx.moveTo(X(n.pos), Y(n.depth)); ctx.lineTo(X(k.pos), Y(k.depth)); ctx.stroke(); }
  const colorOf = (n) => (n.w == null ? (matchMedia("(prefers-color-scheme: dark)").matches ? "#cfd9ee" : "#2b2140") : n.w > 0.3 ? AGREE : n.w < -0.1 ? DISAGREE : NEUTRAL);
  const pts = [];
  for (const n of byId.values()) {
    if (n.pos == null) continue;
    ctx.beginPath(); ctx.arc(X(n.pos), Y(n.depth), r, 0, Math.PI * 2); ctx.fillStyle = colorOf(n); ctx.fill();
    pts.push([X(n.pos), Y(n.depth), n]);
  }
  cv.onmousemove = (e) => {
    const b = cv.getBoundingClientRect(), mx = e.clientX - b.left, my = e.clientY - b.top;
    const hit = pts.find(([x, y]) => (x - mx) ** 2 + (y - my) ** 2 <= (r + 3) ** 2);
    cv.title = hit ? `${hit[2].w == null ? "first message" : "agreement " + hit[2].w}: ${hit[2].text}` : "";
  };
  const list = [...byId.values()].sort((a, b) => (a.depth ?? 0) - (b.depth ?? 0)).slice(0, 60);
  $("m-msgs").innerHTML = list.map((n) => {
    const cls = n.w == null ? "r" : n.w > 0.3 ? "a" : n.w < -0.1 ? "d" : "n";
    const lab = n.w == null ? "first" : (n.w > 0 ? "+" : "") + n.w.toFixed(2);
    const t = document.createElement("div"); t.className = "t"; t.textContent = n.text || ""; t.lang = "fa";
    return `<div class="msg"><span class="w ${cls}">${lab}</span>${t.outerHTML}</div>`;
  }).join("");
}

function closeModal() { $("modal").hidden = true; }
$("m-close").addEventListener("click", closeModal);
$("modal").addEventListener("click", (e) => { if (e.target === $("modal")) closeModal(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeModal(); });

init();

// ---------------------------------------------------------------- Python environment bar
(async function envBar() {
  try {
    const r = await fetch("/api/env", { cache: "no-store" });
    if (!r.ok) return;
    const e = await r.json();
    document.getElementById("env-name").textContent = e.name;
    document.getElementById("env-info").textContent = `· Python ${e.python} · ` +
      Object.entries(e.packages).map(([k, v]) => `${k} ${v}`).join(", ");
    document.getElementById("envbar").hidden = false;
  } catch (_) { return; }
  document.getElementById("btn-env").onclick = async () => {
    if (!confirm("Stop the app and open the environment setup page?")) return;
    const r = await fetch("/api/env/setup", { method: "POST" });
    if (!r.ok) { alert((await r.json().catch(() => ({}))).detail || "Not possible right now."); return; }
    for (let i = 0; i < 60; i++) {
      await new Promise((res) => setTimeout(res, 600));
      try { const s = await fetch("/api/env/status", { cache: "no-store" }); if (s.ok) { location.href = "/"; return; } }
      catch (_) { /* switching */ }
    }
  };
})();
