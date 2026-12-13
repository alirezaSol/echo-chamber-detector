// Pulse chart: a group's timeline as one glowing line over time slots, from -1 to +1.
// Pulse.mount(container, { url(unit) -> fetch URL, title, up, mid, down, note, min, max, base })
// min/max: the value range (default -1..+1); base: the reference line (default 0), where
// slots without a signal and stretches without messages are drawn.
// The timeline JSON: { unit, recommended_unit, slot_seconds, points: [[iso, value|null, messages], ...] }
(function () {
  const UNITS = [["minute", "Minute"], ["hour", "Hour"], ["day", "Day"]];
  const STEP = 7;            // px per time slot
  const GAP = 18;            // px for a stretch of empty slots (drawn as a flat line)
  const H = 190, PAD = 16;
  const LINE = "#3dff8f", DIM = "rgba(61,255,143,.35)";
  const faDate = new Intl.DateTimeFormat("fa-IR-u-ca-persian", { year: "numeric", month: "2-digit", day: "2-digit", timeZone: "Asia/Tehran" });
  const faTime = new Intl.DateTimeFormat("fa-IR-u-ca-persian", { year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", timeZone: "Asia/Tehran" });
  const enTime = new Intl.DateTimeFormat("en-GB", { year: "numeric", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", timeZone: "UTC" });

  function css() {
    if (document.getElementById("pulse-css")) return;
    const s = document.createElement("style");
    s.id = "pulse-css";
    s.textContent = `
.pulse { margin: 6px 0 16px; min-width: 0; max-width: 100%; }
.pulse-head { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 6px; }
.pulse-title { font-size: 13px; font-weight: 600; color: var(--text); }
.pulse-units { display: inline-flex; border: 1px solid var(--line); border-radius: 9px; overflow: hidden; margin-left: auto; }
.pulse-units button { font: inherit; font-size: 12.5px; padding: 4px 11px; border: 0; background: var(--card); color: var(--text); cursor: pointer; }
.pulse-units button + button { border-left: 1px solid var(--line); }
.pulse-units button.on { background: #0b2a1a; color: ${LINE}; font-weight: 700; }
.pulse-units button small { font-size: 10px; opacity: .8; margin-left: 4px; }
.pulse-screen { position: relative; max-width: 100%; background: #03110a; border-radius: 12px; border: 1px solid #0f3a24;
  box-shadow: inset 0 0 30px rgba(0,0,0,.7); overflow: hidden; }
.pulse-scroll { overflow-x: auto; overflow-y: hidden; margin-left: 44px; max-width: calc(100% - 44px); }
.pulse-scroll canvas { display: block; }
.pulse-axis { position: absolute; left: 0; top: 0; width: 44px; height: ${H}px; font: 11px ui-monospace, Menlo, monospace;
  color: rgba(61,255,143,.75); border-right: 1px solid rgba(61,255,143,.15); background: #03110a; z-index: 1; }
.pulse-axis span { position: absolute; right: 6px; transform: translateY(-50%); }
.pulse-read { font: 12px ui-monospace, Menlo, monospace; color: var(--muted); min-height: 18px; margin-top: 6px; }
.pulse-read b { color: var(--text); }
.pulse-legend { font-size: 12px; color: var(--muted); margin-top: 2px; }
.pulse-msg { position: absolute; inset: 0; display: grid; place-items: center; color: rgba(61,255,143,.8); font-size: 13px; }`;
    document.head.appendChild(s);
  }

  function mount(el, opts) {
    css();
    const MIN = opts.min ?? -1, MAX = opts.max ?? 1, BASE = opts.base ?? 0;
    const lab = (v) => (v > 0 && MIN < 0 ? "+" : "") + String(v).replace("-", "−");
    const Y = (v) => PAD + (H - 2 * PAD) * (MAX - v) / (MAX - MIN);
    el.innerHTML = `<div class="pulse">
      <div class="pulse-head"><span class="pulse-title">${opts.title}</span>
        <span class="pulse-units">${UNITS.map(([u, l]) => `<button data-u="${u}">${l}</button>`).join("")}</span></div>
      <div class="pulse-screen"><div class="pulse-axis"><span style="top:${PAD}px">${lab(MAX)}</span><span style="top:${Y(BASE)}px">${lab(BASE)}</span><span style="top:${H - PAD}px">${lab(MIN)}</span></div>
        <div class="pulse-scroll"><canvas height="${H}"></canvas></div><div class="pulse-msg">Loading…</div></div>
      <div class="pulse-read"></div>
      <div class="pulse-legend">${lab(MAX)} = ${opts.up} · ${lab(BASE)} = ${opts.mid} · ${lab(MIN)} = ${opts.down}. ${opts.note || ""}</div></div>`;
    const cv = el.querySelector("canvas"), scroll = el.querySelector(".pulse-scroll"), msg = el.querySelector(".pulse-msg");
    const read = el.querySelector(".pulse-read");
    let data = null, xs = [], anim = 0;

    async function load(unit) {
      msg.hidden = false; msg.textContent = "Loading…"; read.textContent = "";
      try {
        const r = await fetch(opts.url(unit));
        const j = await r.json();
        if (!r.ok) throw new Error(j.detail || r.statusText);
        data = j;
        el.querySelectorAll(".pulse-units button").forEach((b) => {
          const u = b.dataset.u;
          b.classList.toggle("on", u === j.unit);
          b.innerHTML = UNITS.find((x) => x[0] === u)[1] + (u === j.recommended_unit ? "<small>recommended</small>" : "");
        });
        draw(true);
      } catch (e) { msg.hidden = false; msg.textContent = e.message; }
    }

    function draw(animate) {
      const pts = data.points || [];
      const usable = pts.filter((p) => p[1] !== null).length;
      if (!pts.length) { msg.hidden = false; msg.textContent = "No messages."; cv.width = 0; return; }
      msg.hidden = usable > 0; msg.textContent = usable ? "" : "No signal: nobody with a side wrote in this group.";
      // x positions: one STEP per slot, a fixed GAP for a run of empty slots
      const viewW = scroll.clientWidth || 600;
      // the whole history fits the screen when each slot can get at least 2 px; longer ones scroll
      const sec = data.slot_seconds;
      let gaps = 0, prev = null;
      for (const p of pts) { const t = Date.parse(p[0]) / 1000; if (prev !== null && (t - prev) / sec > 1.5) gaps++; prev = t; }
      const fit = (viewW - 24) / Math.max(1, (pts.length - 1 - gaps) + gaps * (GAP / STEP));
      const step = Math.max(2, Math.min(STEP, fit)), gap = step * GAP / STEP;
      xs = []; let x = 10; prev = null;
      for (const p of pts) {
        const t = Date.parse(p[0]) / 1000;
        if (prev !== null) x += (t - prev) / sec > 1.5 ? gap : step;
        xs.push(x); prev = t;
      }
      let width = Math.max(viewW, x + 14), scale = 1;
      if (width > 30000) { scale = 30000 / width; width = 30000; xs = xs.map((v) => v * scale); }
      scale *= step / STEP;                      // gap test and line offsets follow the slot width
      const dpr = window.devicePixelRatio || 1;
      cv.style.width = width + "px"; cv.style.height = H + "px";
      cv.width = Math.round(width * dpr); cv.height = Math.round(H * dpr);
      const ctx = cv.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      cancelAnimationFrame(anim);
      const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
      const t0 = performance.now(), dur = animate && !still ? 1400 : 0;
      scroll.scrollLeft = 0;
      const frame = (now) => {
        const k = dur ? Math.min(1, (now - t0) / dur) : 1;
        const upto = Math.max(1, Math.round(pts.length * k));
        ctx.clearRect(0, 0, width, H);
        // grid
        ctx.lineWidth = 1;
        for (let gx = 0; gx < width; gx += 8) { ctx.strokeStyle = gx % 40 ? "rgba(61,255,143,.05)" : "rgba(61,255,143,.13)"; ctx.beginPath(); ctx.moveTo(gx + .5, 0); ctx.lineTo(gx + .5, H); ctx.stroke(); }
        for (let gy = 0; gy < H; gy += 8) { ctx.strokeStyle = gy % 40 ? "rgba(61,255,143,.05)" : "rgba(61,255,143,.13)"; ctx.beginPath(); ctx.moveTo(0, gy + .5); ctx.lineTo(width, gy + .5); ctx.stroke(); }
        ctx.strokeStyle = "rgba(61,255,143,.35)"; ctx.setLineDash([3, 4]);
        ctx.beginPath(); ctx.moveTo(0, Y(BASE) + .5); ctx.lineTo(width, Y(BASE) + .5); ctx.stroke(); ctx.setLineDash([]);
        // date ticks
        ctx.fillStyle = "rgba(61,255,143,.6)"; ctx.font = "10px ui-monospace, Menlo, monospace";
        let lastX = -999;
        for (let i = 0; i < pts.length; i++) {
          if (xs[i] - lastX < 130) continue;
          lastX = xs[i];
          const d = new Date(pts[i][0]);
          ctx.fillText(data.unit === "day" ? faDate.format(d) : faTime.format(d), xs[i] + 2, H - 4);
          ctx.fillRect(xs[i], H - 16, 1, 5);
        }
        // the trace: bright between neighbouring slots that both have a value, faint across a
        // stretch without messages, nothing where there is no value yet
        const val = (i) => pts[i][1];
        const gapAt = (i) => xs[i] - xs[i - 1] > STEP * scale + 1;
        ctx.lineJoin = "round"; ctx.lineWidth = 1.2; ctx.strokeStyle = DIM;
        ctx.beginPath();                          // a quiet stretch: a faint straight bridge
        for (let i = 1; i < upto; i++) {
          if (val(i - 1) === null || val(i) === null || !gapAt(i)) continue;
          ctx.moveTo(xs[i - 1], Y(val(i - 1))); ctx.lineTo(xs[i], Y(val(i)));
        }
        ctx.stroke();
        ctx.lineWidth = 2; ctx.strokeStyle = LINE; ctx.shadowColor = LINE; ctx.shadowBlur = 8;
        ctx.beginPath();
        for (let i = 0; i < upto; i++) {
          if (val(i) === null) continue;
          const joined = i > 0 && val(i - 1) !== null && !gapAt(i);
          if (joined) ctx.lineTo(xs[i], Y(val(i)));
          else ctx.moveTo(xs[i], Y(val(i)));
        }
        ctx.stroke();
        ctx.shadowBlur = 0;
        ctx.fillStyle = LINE;                     // lone values: a dot
        for (let i = 0; i < upto; i++) {
          if (val(i) === null) continue;
          const left = i > 0 && val(i - 1) !== null;
          const right = i + 1 < upto && val(i + 1) !== null;
          if (!left && !right) { ctx.beginPath(); ctx.arc(xs[i], Y(val(i)), 2.2, 0, Math.PI * 2); ctx.fill(); }
        }
        // the moving head
        const hx = xs[upto - 1], hv = pts[upto - 1][1] === null ? BASE : pts[upto - 1][1];
        ctx.fillStyle = "#d8ffe9"; ctx.shadowColor = LINE; ctx.shadowBlur = 14;
        ctx.beginPath(); ctx.arc(hx, Y(hv), 3, 0, Math.PI * 2); ctx.fill(); ctx.shadowBlur = 0;
        if (dur && hx > scroll.scrollLeft + viewW - 40) scroll.scrollLeft = hx - viewW + 40;
        if (k < 1) anim = requestAnimationFrame(frame);
      };
      anim = requestAnimationFrame(frame);
      const used = pts.length, rec = data.recommended_unit;
      read.innerHTML = `${used.toLocaleString()} ${data.unit} slots with messages · ${usable.toLocaleString()} with a signal` +
        (rec && rec !== data.unit ? ` · recommended for this group: <b>${rec}</b>` : "");
    }

    cv.addEventListener("mousemove", (e) => {
      if (!data || !xs.length) return;
      const x = e.offsetX;
      let lo = 0, hi = xs.length - 1;
      while (lo < hi) { const m = (lo + hi) >> 1; if (xs[m] < x) lo = m + 1; else hi = m; }
      const i = lo > 0 && Math.abs(xs[lo - 1] - x) < Math.abs(xs[lo] - x) ? lo - 1 : lo;
      const p = data.points[i], d = new Date(p[0]);
      read.innerHTML = `<b>${faTime.format(d)}</b> (${enTime.format(d)} UTC) · value <b>${p[1] === null ? "no signal" : p[1].toFixed(2)}</b> · ${p[2].toLocaleString()} messages`;
    });
    el.querySelectorAll(".pulse-units button").forEach((b) => (b.onclick = () => load(b.dataset.u)));
    load("");
  }

  window.Pulse = { mount };
})();
