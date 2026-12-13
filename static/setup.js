// Step 0: create the Python environment, install the packages, start the app.
const $ = (id) => document.getElementById(id);
const NAME_RE = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,39}$/;
let polling = null, lastLog = -1, readyEnv = null;

async function api(path, body) {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" },
                                        body: JSON.stringify(body) } : {});
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.detail || r.statusText);
  return j;
}

function esc(s) { return String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }

function showMsg(kind, text) {
  const m = $("msg");
  m.hidden = !text; m.className = "msg " + kind; m.textContent = text || "";
}

function renderEnvs(st) {
  const list = st.envs;
  $("have").hidden = !list.length;
  $("env-list").innerHTML = list.map((e) => {
    const pk = Object.entries(e.packages || {}).map(([k, v]) => `${k} ${v}`).join(" · ");
    const badge = e.ready ? `<span class="badge ok">ready</span>` : `<span class="badge bad">not finished</span>`;
    const use = e.ready ? `<button class="primary" data-act="start" data-name="${esc(e.name)}">Use this one</button>` : "";
    return `<div class="env-row ${e.name === st.active ? "active" : ""}">
      <div><div class="t">${esc(e.name)} ${badge}</div>
        <div class="muted small" style="margin:2px 0 0">${e.python ? "Python " + esc(e.python) + " · " : ""}${esc(pk) || "packages not installed"}${e.created ? " · " + esc(e.created) : ""}</div></div>
      <div class="acts">${use}
        <button data-act="repair" data-name="${esc(e.name)}" title="Delete and install again">Repair</button>
        <button data-act="delete" data-name="${esc(e.name)}">Remove</button></div></div>`;
  }).join("");
  $("pkgs").innerHTML = st.requirements.map((r) => `<code>${esc(r)}</code>`).join("");
}

function renderState(s) {
  const busy = s.busy;
  $("btn-create").disabled = busy;
  document.querySelectorAll("#env-list button").forEach((b) => (b.disabled = busy));
  if (busy || s.log.length) {
    $("prog").hidden = false;
    $("pbar").style.width = Math.round(s.progress * 100) + "%";
    $("pstep").textContent = s.step;
    if (s.log.length !== lastLog) {
      const pre = $("plog"), atEnd = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 30;
      pre.textContent = s.log.join("\n");
      if (atEnd) pre.scrollTop = pre.scrollHeight;
      lastLog = s.log.length;
    }
  }
  if (s.error) showMsg("err", s.error);
  else if (s.done) showMsg("ok", `Environment '${s.env}' is ready.`);
  readyEnv = s.done && !busy ? s.env : readyEnv;
  $("start-row").hidden = !readyEnv;
}

async function refresh() {
  const st = await api("/api/env/status");
  renderEnvs(st);
  renderState(st.state);
  if (!st.state.busy && polling) { clearInterval(polling); polling = null; }
  return st;
}

function poll() { if (!polling) polling = setInterval(() => refresh().catch(() => {}), 900); }

async function loadPythons() {
  const { pythons } = await api("/api/env/pythons");
  const sel = $("f-python");
  sel.innerHTML = pythons.map((p) =>
    `<option value="${esc(p.path)}" ${p.ok ? "" : "disabled"}>Python ${esc(p.version)} — ${esc(p.path)}${p.ok ? "" : " (" + esc(p.why) + ")"}</option>`).join("")
    || `<option disabled>No Python 3 found</option>`;
  const first = pythons.find((p) => p.ok);
  if (first) sel.value = first.path;
  else showMsg("err", "No usable Python found: Python 3.10 or newer with the venv module is needed.");
}

async function startApp(name) {
  showMsg("ok", `Starting with environment '${name}'…`);
  document.querySelectorAll("button").forEach((b) => (b.disabled = true));
  try { await api("/api/env/start", { name }); }
  catch (e) { showMsg("err", e.message); document.querySelectorAll("button").forEach((b) => (b.disabled = false)); return; }
  // the launcher hands its port over to the app: wait until the app answers, then open it
  for (let i = 0; i < 120; i++) {
    await new Promise((r) => setTimeout(r, 700));
    try {
      const r = await fetch("/api/env", { cache: "no-store" });
      if (r.ok) { location.href = "/"; return; }
    } catch (_) { /* still starting */ }
  }
  showMsg("err", "The app did not start. Look at the terminal where start.sh runs.");
}

$("btn-create").onclick = async () => {
  const name = $("f-name").value.trim();
  const err = $("name-err");
  err.hidden = true;
  if (!NAME_RE.test(name)) {
    err.textContent = "Use 1–40 letters, digits, '.', '_' or '-', starting with a letter or digit.";
    err.hidden = false; $("f-name").focus(); return;
  }
  showMsg("", ""); readyEnv = null; lastLog = -1;
  try { await api("/api/env/create", { name, python: $("f-python").value }); poll(); refresh(); }
  catch (e) { err.textContent = e.message; err.hidden = false; }
};

$("env-list").onclick = async (ev) => {
  const b = ev.target.closest("button"); if (!b) return;
  const { act, name } = b.dataset;
  if (act === "start") return startApp(name);
  if (act === "delete" && !confirm(`Remove the environment '${name}'? Its packages are deleted.`)) return;
  if (act === "repair" && !confirm(`Delete '${name}' and install its packages again?`)) return;
  try { showMsg("", ""); lastLog = -1; readyEnv = null; await api(`/api/env/${act}`, { name }); if (act === "repair") poll(); refresh(); }
  catch (e) { showMsg("err", e.message); }
};

$("btn-start").onclick = () => readyEnv && startApp(readyEnv);
$("f-name").addEventListener("keydown", (e) => { if (e.key === "Enter") $("btn-create").click(); });

refresh().then((st) => { if (st.state.busy) poll(); }).catch((e) => showMsg("err", e.message));
loadPythons().catch((e) => showMsg("err", e.message));
