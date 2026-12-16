import { resizeBilinear, makeBatch, analyzeFeatures, cam as camFor } from "./core.js";

const ORT_VER = "1.22.0";
ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VER}/dist/`;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const CLASS_INFO = {
  "Superficial-Intermediate": ["Normal", "#2e7d32", "Mature squamous cells: large flat polygonal cytoplasm with a small, dense nucleus."],
  "Parabasal": ["Normal", "#43a047", "Small, round immature squamous cells with a high nucleus-to-cytoplasm ratio."],
  "Metaplastic": ["Benign", "#f9a825", "Cells from the transformation zone undergoing squamous metaplasia; rounded, with dense cytoplasm."],
  "Koilocytotic": ["Abnormal", "#ef6c00", "Perinuclear halo with an enlarged, irregular nucleus — a classic cytopathic sign of HPV."],
  "Dyskeratotic": ["Abnormal", "#c62828", "Prematurely keratinised cells, often in clusters, with dense orange cytoplasm."],
};
const ICON = { Normal: "🟢", Benign: "🟡", Abnormal: "🔴" };
const CMAPS = {  // [position, r, g, b] stops (0-255), approximations of the matplotlib maps
  jet: [[0, 0, 0, 128], [.11, 0, 0, 255], [.35, 0, 255, 255], [.5, 128, 255, 128], [.65, 255, 255, 0], [.89, 255, 0, 0], [1, 128, 0, 0]],
  turbo: [[0, 48, 18, 59], [.13, 70, 107, 227], [.25, 41, 170, 245], [.38, 28, 225, 172], [.5, 115, 254, 93], [.63, 200, 239, 52], [.75, 250, 186, 57], [.88, 236, 97, 19], [1, 122, 4, 3]],
  inferno: [[0, 0, 0, 4], [.25, 87, 16, 110], [.5, 188, 55, 84], [.75, 249, 142, 9], [1, 252, 255, 164]],
  viridis: [[0, 68, 1, 84], [.25, 59, 82, 139], [.5, 33, 145, 140], [.75, 94, 201, 98], [1, 253, 231, 37]],
  magma: [[0, 0, 0, 4], [.25, 81, 18, 124], [.5, 183, 55, 121], [.75, 252, 137, 97], [1, 252, 253, 191]],
};
const $ = s => document.querySelector(s);
const fmtPct = v => `${(v * 100).toFixed(1)}%`;
const PLOT_CFG = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d"] };

const S = { cfg: null, W: null, b: null, K: 5, D: 2048, HW: 49, session: null, cells: [], sel: null,
            explain: {}, errors: [], showModelView: false, filter: null, onlyReferred: false, sort: ["entropy", -1] };
const ctl = () => ({ mc: +$("#mc").value, tta: $("#tta").checked, thr: +$("#thr").value,
                     alpha: +$("#alpha").value, cmap: $("#cmap").value });

// ---------------------------------------------------------------- model loading
async function fetchWithProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const total = +res.headers.get("content-length") || 0;
  if (!res.body || !total) { const buf = await res.arrayBuffer(); onProgress(1); return buf; }
  const reader = res.body.getReader(), chunks = []; let got = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; chunks.push(value); got += value.length; onProgress(got / total); }
  const out = new Uint8Array(got); let o = 0; for (const c of chunks) { out.set(c, o); o += c.length; }
  return out.buffer;
}

async function loadModel() {
  const setP = (p, label) => { $("#modelBar").style.width = `${Math.round(p * 100)}%`; $("#modelPct").textContent = `${Math.round(p * 100)}%`; if (label) $("#modelLabel").textContent = label; };
  try {
    S.cfg = await (await fetch("model/config.json")).json();
    [S.K, S.D] = S.cfg.head_shape; S.HW = S.cfg.feature_map[1] * S.cfg.feature_map[2];
    const head = new Float32Array(await (await fetch("model/head.bin")).arrayBuffer());
    S.W = head.subarray(0, S.K * S.D); S.b = head.subarray(S.K * S.D);
    $("#thr").value = (S.cfg.entropy_threshold ?? 0.6).toFixed(2); $("#thr").max = Math.log(S.K).toFixed(2);
    renderSideMetrics(); renderCard(); syncLabels();
    const buf = await fetchWithProgress("model/backbone.onnx", p => setP(p * 0.92, "Downloading model (73 MB, cached after first visit)…"));
    setP(0.95, "Initialising inference engine…");
    S.session = await ort.InferenceSession.create(new Uint8Array(buf), { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    setP(1, `✅ ${S.cfg.model_name} ready (in-browser, WebAssembly)`);
    $("#modelStatus").classList.add("ready");
    processQueue();
  } catch (e) {
    console.error(e); $("#modelLabel").textContent = `❌ Model failed to load: ${e.message}`;
  }
}

// ---------------------------------------------------------------- image intake
const queue = [];
let busy = false;
async function addFiles(fileList) {
  for (const f of fileList) {
    if (!/\.(bmp|png|jpe?g)$/i.test(f.name) && !/^image\/(bmp|png|jpeg)/.test(f.type)) { S.errors.push(`${f.name} (unsupported type)`); continue; }
    const id = `${f.name}#${f.size}#${f.lastModified}`;
    if (S.cells.some(c => c.id === id) || queue.some(q => q.id === id)) continue;
    queue.push({ id, file: f });
  }
  processQueue();
}

async function processQueue() {
  if (busy || !S.session) { updateQueueLabel(); return; }
  busy = true;
  while (queue.length) {
    updateQueueLabel();
    const { id, file } = queue.shift();
    try { S.cells.push(await runCell(id, file)); if (!S.sel) S.sel = id; }
    catch (e) { console.error(e); S.errors.push(file.name); }
    renderAll();
    await new Promise(r => setTimeout(r, 0));
  }
  busy = false; updateQueueLabel();
}
function updateQueueLabel() {
  const q = queue.length ? `Analysing… ${queue.length} image(s) in queue` + (S.session ? "" : " (waiting for model)") : "";
  const err = S.errors.length ? `⚠️ Could not read ${S.errors.length} file(s): ${S.errors.join(", ")}` : "";
  $("#queue").textContent = [q, err].filter(Boolean).join(" · ");
}

async function runCell(id, file) {
  const bmp = await createImageBitmap(file, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const w = bmp.width, h = bmp.height;
  const cv = Object.assign(document.createElement("canvas"), { width: w, height: h });
  const cx = cv.getContext("2d", { willReadFrequently: true }); cx.drawImage(bmp, 0, 0);
  const rgba = cx.getImageData(0, 0, w, h).data;
  const s = S.cfg.img_size, rgb = resizeBilinear(rgba, w, h, s, s);
  const x = makeBatch(rgb, s, S.cfg.mean, S.cfg.std);
  const out = await S.session.run({ input: new ort.Tensor("float32", x, [3, 3, s, s]) });
  const features = new Float32Array(out.features.data);
  let seed = 0; for (let i = 0; i < id.length; i++) seed = (seed * 31 + id.charCodeAt(i)) | 0;
  return { id, name: file.name, url: URL.createObjectURL(file), w, h, src: cv, rgb, features, seed };
}

// ---------------------------------------------------------------- analysis (cheap: cached features)
function results() {
  const { mc, tta, thr } = ctl();
  return S.cells.map(c => {
    const r = analyzeFeatures(c.features, S.W, S.b, { K: S.K, D: S.D, HW: S.HW, p: S.cfg.drop_rate, mc, tta, seed: c.seed });
    const k = r.probs.indexOf(Math.max(...r.probs)), label = S.cfg.classes[k];
    return { cell: c, ...r, k, label, group: (CLASS_INFO[label] || ["—"])[0], conf: r.probs[k], refer: r.entropy > thr };
  });
}

// ---------------------------------------------------------------- drawing helpers
function colormap(name, v) {
  const st = CMAPS[name] || CMAPS.jet;
  for (let i = 1; i < st.length; i++) if (v <= st[i][0]) {
    const [p0, ...a] = st[i - 1], [p1, ...b] = st[i], t = (v - p0) / (p1 - p0 || 1);
    return a.map((x, j) => x + (b[j] - x) * t);
  }
  return st[st.length - 1].slice(1);
}
function drawCam(canvas, cell, cls) {
  const { alpha, cmap } = ctl();
  const maxSide = 360, sc = Math.min(1, maxSide / Math.max(cell.w, cell.h));
  const W = Math.max(1, Math.round(cell.w * sc)), H = Math.max(1, Math.round(cell.h * sc));
  canvas.width = W; canvas.height = H;
  const cx = canvas.getContext("2d", { willReadFrequently: true });
  cx.imageSmoothingQuality = "high"; cx.drawImage(cell.src, 0, 0, W, H);
  const base = cx.getImageData(0, 0, W, H);
  const n = Math.round(Math.sqrt(S.HW)), cam = camFor(cell.features, S.W, cls, S.D, S.HW);
  const small = Object.assign(document.createElement("canvas"), { width: n, height: n }), sx = small.getContext("2d");
  const id = sx.createImageData(n, n);
  for (let j = 0; j < S.HW; j++) { const g = Math.round(cam[j] * 255); id.data.set([g, g, g, 255], j * 4); }
  sx.putImageData(id, 0, 0);
  const up = Object.assign(document.createElement("canvas"), { width: W, height: H }), ux = up.getContext("2d", { willReadFrequently: true });
  ux.imageSmoothingEnabled = true; ux.imageSmoothingQuality = "high"; ux.drawImage(small, 0, 0, W, H);
  const heat = ux.getImageData(0, 0, W, H).data, px = base.data;
  for (let i = 0; i < px.length; i += 4) {
    const [r, g, b] = colormap(cmap, heat[i] / 255);
    px[i] = (1 - alpha) * px[i] + alpha * r; px[i + 1] = (1 - alpha) * px[i + 1] + alpha * g; px[i + 2] = (1 - alpha) * px[i + 2] + alpha * b;
  }
  cx.putImageData(base, 0, 0);
}
function drawPlain(canvas, cell) {
  const maxSide = 360, sc = Math.min(1, maxSide / Math.max(cell.w, cell.h));
  canvas.width = Math.max(1, Math.round(cell.w * sc)); canvas.height = Math.max(1, Math.round(cell.h * sc));
  const cx = canvas.getContext("2d"); cx.imageSmoothingQuality = "high"; cx.drawImage(cell.src, 0, 0, canvas.width, canvas.height);
}
function drawModelView(canvas, cell) {
  const s = S.cfg.img_size; canvas.width = s; canvas.height = s;
  const cx = canvas.getContext("2d"), id = cx.createImageData(s, s);
  for (let i = 0, j = 0; i < cell.rgb.length; i += 3, j += 4) id.data.set([cell.rgb[i], cell.rgb[i + 1], cell.rgb[i + 2], 255], j);
  cx.putImageData(id, 0, 0);
}

// ---------------------------------------------------------------- render: sidebar + strip
function renderSideMetrics() {
  const tm = S.cfg.test_metrics || {};
  const m = [["Test accuracy", tm.acc], ["Macro-F1", tm.f1], ["Cohen κ", tm.kappa], ["AUC", tm.auc]];
  $("#sideMetrics").innerHTML = `<div class="muted small" style="grid-column:1/3">Model: <b>${S.cfg.model_name}</b> · held-out test set</div>` +
    m.map(([k, v]) => `<div class="m"><div class="k">${k}</div><div class="v">${v == null ? "—" : v.toFixed(3)}</div></div>`).join("");
}
function syncLabels() {
  const c = ctl();
  $("#mcVal").textContent = c.mc; $("#thrVal").textContent = c.thr.toFixed(2); $("#alphaVal").textContent = c.alpha.toFixed(2);
}

function renderStrip(R) {
  $("#strip").innerHTML = "";
  for (const r of R) {
    const d = document.createElement("div");
    d.className = "thumb" + (r.cell.id === S.sel ? " sel" : "");
    d.title = `${r.cell.name} → ${r.label} (${fmtPct(r.conf)})`;
    d.innerHTML = `<button class="x" title="Remove">✕</button>${r.refer ? '<span class="flag">⚠️</span>' : ""}<img src="${r.cell.url}" alt="">` +
      `<div class="cap">${ICON[r.group] || "⚪"} ${r.label}</div><div class="cap muted">${fmtPct(r.conf)}</div>`;
    d.onclick = e => {
      if (e.target.classList.contains("x")) { S.cells = S.cells.filter(c => c.id !== r.cell.id); if (S.sel === r.cell.id) S.sel = S.cells[0]?.id ?? null; }
      else S.sel = r.cell.id;
      renderAll();
    };
    $("#strip").appendChild(d);
  }
}

// ---------------------------------------------------------------- render: detail
function renderDetail(R) {
  const el = $("#detail");
  const r = R.find(x => x.cell.id === S.sel);
  if (!r) { el.innerHTML = S.cells.length ? "" : `<div class="empty">👆 Add one or more SIPaKMeD-style single-cell crops. Every control in the sidebar updates the results instantly.</div>`; return; }
  const { thr } = ctl(), cls = S.cfg.classes, [group, , desc] = CLASS_INFO[r.label] || ["—", "#888", ""];
  const explain = S.explain[r.cell.id] ?? r.k, dH = r.entropy - thr;
  el.innerHTML = `
  <div class="grid2">
    <div class="card">
      <div class="row between"><b>${r.cell.name}</b>
        <label class="small">Explain class&nbsp;<select class="inline" id="explainSel">${cls.map((c, i) => `<option value="${i}" ${i === explain ? "selected" : ""}>${c}</option>`).join("")}</select></label></div>
      <div class="imgs">
        <figure><canvas id="cvIn"></canvas><figcaption>Input (${r.cell.w}×${r.cell.h})</figcaption></figure>
        <figure><canvas id="cvCam"></canvas><figcaption>Grad-CAM → ${cls[explain]}</figcaption></figure>
      </div>
      <label class="switch" style="margin-top:12px"><input type="checkbox" id="mvToggle" ${S.showModelView ? "checked" : ""}/><span></span> Show what the model sees (224 × 224)</label>
      <div id="mvWrap" style="display:${S.showModelView ? "block" : "none"}"><canvas id="cvMv" style="width:224px;border-radius:8px"></canvas></div>
    </div>
    <div class="card">
      <div class="pred-title">${ICON[group] || "⚪"} ${r.label}</div>
      <div class="muted small"><b>${group}</b> — ${desc}</div>
      <div class="kpis">
        <div class="kpi"><div class="k">Confidence</div><div class="v">${fmtPct(r.conf)}</div></div>
        <div class="kpi"><div class="k">Entropy</div><div class="v">${r.entropy.toFixed(3)}</div><div class="d ${dH > 0 ? "up" : "down"}">${dH >= 0 ? "▲" : "▼"} ${Math.abs(dH).toFixed(3)} vs threshold</div></div>
        <div class="kpi"><div class="k">Epistemic (MI)</div><div class="v">${r.mi == null ? "—" : r.mi.toFixed(4)}</div></div>
      </div>
      <div class="alert ${r.refer ? "bad" : "ok"}">${r.refer ? "⚠️ High uncertainty → refer to a cytopathologist." : "✅ Uncertainty within the accepted range."}</div>
      <div id="plProb" style="height:250px"></div>
    </div>
  </div>
  <div class="grid2b">
    <div class="card"><div id="plGauge" style="height:230px"></div></div>
    <div class="card"><div id="plMc" style="height:300px"></div></div>
  </div>`;
  drawPlain($("#cvIn"), r.cell); drawCam($("#cvCam"), r.cell, explain);
  if (S.showModelView) drawModelView($("#cvMv"), r.cell);
  $("#explainSel").onchange = e => { S.explain[r.cell.id] = +e.target.value; renderAll(); };
  $("#mvToggle").onchange = e => { S.showModelView = e.target.checked; renderAll(); };

  const sd = r.samples ? cls.map((_, c) => { const m = r.samples.reduce((a, s) => a + s[c], 0) / r.samples.length; return Math.sqrt(r.samples.reduce((a, s) => a + (s[c] - m) ** 2, 0) / r.samples.length); }) : null;
  Plotly.react("plProb", [{
    type: "bar", orientation: "h", x: r.probs, y: cls, text: r.probs.map(fmtPct), textposition: "outside",
    marker: { color: cls.map(c => (c === r.label ? CLASS_INFO[c][1] : "#b0bec5")) },
    error_x: { type: "data", array: sd || [], visible: !!sd, color: "#455a64" }, hovertemplate: "%{y}: %{x:.2%}<extra></extra>",
  }], { margin: { l: 150, r: 40, t: 30, b: 30 }, title: { text: "Class probabilities" + (sd ? " ± MC-dropout SD" : ""), font: { size: 14 } },
        xaxis: { range: [0, 1.15], tickformat: ".0%" }, yaxis: { autorange: "reversed" } }, PLOT_CFG);

  const hmax = Math.log(S.K);
  Plotly.react("plGauge", [{
    type: "indicator", mode: "gauge+number", value: r.entropy, number: { valueformat: ".3f" }, title: { text: "Predictive entropy", font: { size: 14 } },
    gauge: { axis: { range: [0, hmax] }, bar: { color: "#37474f" }, steps: [{ range: [0, thr], color: "#c8e6c9" }, { range: [thr, hmax], color: "#ffcdd2" }],
             threshold: { line: { color: "#c62828", width: 3 }, value: thr } },
  }], { margin: { l: 25, r: 25, t: 50, b: 10 } }, PLOT_CFG);

  if (r.samples) {
    Plotly.react("plMc", cls.map((c, j) => ({ type: "box", name: c, y: r.samples.map(s => s[j]), boxpoints: "all", jitter: .4, pointpos: 0,
      marker: { color: CLASS_INFO[c][1], size: 4 }, line: { color: CLASS_INFO[c][1] } })),
      { showlegend: false, margin: { l: 45, r: 10, t: 40, b: 60 }, yaxis: { tickformat: ".0%", title: "probability" },
        title: { text: `Spread across ${r.samples.length} MC-dropout passes`, font: { size: 14 } } }, PLOT_CFG);
  } else {
    $("#plMc").innerHTML = `<div class="empty">Set <b>MC-dropout passes</b> above 1 to see the uncertainty distribution.</div>`;
  }
}

// ---------------------------------------------------------------- render: batch dashboard
function renderBatch(R) {
  const el = $("#batch");
  if (!R.length) { el.innerHTML = `<div class="empty">Add images in the <b>Analyze</b> tab to fill the dashboard.</div>`; return; }
  const { thr } = ctl(), cls = S.cfg.classes;
  S.filter ??= new Set(cls);
  const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
  const rows = R.filter(r => S.filter.has(r.label) && (!S.onlyReferred || r.refer));
  const [key, dir] = S.sort;
  const val = r => ({ file: r.cell.name, prediction: r.label, confidence: r.conf, entropy: r.entropy, mi: r.mi ?? -1 }[key]);
  rows.sort((a, b) => (val(a) > val(b) ? 1 : val(a) < val(b) ? -1 : 0) * dir);
  el.innerHTML = `
  <div class="kpis kpis4">
    <div class="kpi"><div class="k">Cells analysed</div><div class="v">${R.length}</div></div>
    <div class="kpi"><div class="k">Abnormal</div><div class="v">${fmtPct(mean(R.map(r => +(r.group === "Abnormal"))))}</div></div>
    <div class="kpi"><div class="k">Referred (H > ${thr.toFixed(2)})</div><div class="v">${fmtPct(mean(R.map(r => +r.refer)))}</div></div>
    <div class="kpi"><div class="k">Mean confidence</div><div class="v">${fmtPct(mean(R.map(r => r.conf)))}</div></div>
  </div>
  <div class="grid2b" style="margin-top:0">
    <div class="card"><div id="plPie" style="height:330px"></div></div>
    <div class="card"><div id="plScatter" style="height:330px"></div></div>
  </div>
  <div class="chips">${cls.map(c => `<button class="chip ${S.filter.has(c) ? "on" : ""}" data-c="${c}" style="${S.filter.has(c) ? `background:${CLASS_INFO[c][1]}` : ""}">${c}</button>`).join("")}
    <label class="switch" style="margin:0 0 0 8px"><input type="checkbox" id="onlyRef" ${S.onlyReferred ? "checked" : ""}/><span></span> Only referred</label>
    <span style="flex:1"></span><button class="btn" id="csv">⬇️ Download CSV</button></div>
  <table><thead><tr>${[["file", "File"], ["prediction", "Prediction"], ["confidence", "Confidence"], ["entropy", "Entropy"], ["mi", "Epistemic (MI)"]]
    .map(([k, t]) => `<th data-k="${k}">${t}${key === k ? (dir > 0 ? " ▲" : " ▼") : ""}</th>`).join("")}<th>Refer?</th></tr></thead>
  <tbody>${rows.map(r => `<tr class="clickable" data-id="${encodeURIComponent(r.cell.id)}"><td>${r.cell.name}</td><td>${ICON[r.group] || ""} ${r.label}</td>
    <td><span class="bar"><i style="width:${r.conf * 100}%"></i></span>${fmtPct(r.conf)}</td><td>${r.entropy.toFixed(3)}</td>
    <td>${r.mi == null ? "—" : r.mi.toFixed(4)}</td><td>${r.refer ? "⚠️ yes" : "no"}</td></tr>`).join("")}</tbody></table>
  <h3>Thumbnails</h3>
  <div class="gallery">${rows.map(r => `<div class="thumb" style="width:auto" data-id="${encodeURIComponent(r.cell.id)}">${r.refer ? '<span class="flag">⚠️</span>' : ""}
    <img src="${r.cell.url}" style="height:110px"><div class="cap">${ICON[r.group] || ""} ${r.label} · ${fmtPct(r.conf)}</div></div>`).join("")}</div>`;

  const present = cls.filter(c => R.some(r => r.label === c));
  const counts = present.map(c => R.filter(r => r.label === c).length);
  Plotly.react("plPie", [{ type: "pie", labels: present, values: counts, hole: .45, marker: { colors: present.map(c => CLASS_INFO[c][1]) }, sort: false }],
    { title: { text: "Predicted classes", font: { size: 14 } }, margin: { l: 10, r: 10, t: 40, b: 10 } }, PLOT_CFG);
  Plotly.react("plScatter", cls.map(c => {
    const g = R.filter(r => r.label === c);
    return { type: "scatter", mode: "markers", name: c, x: g.map(r => r.conf), y: g.map(r => r.entropy), text: g.map(r => r.cell.name), customdata: g.map(r => r.cell.id),
             marker: { color: CLASS_INFO[c][1], size: 12, symbol: g.map(r => (r.refer ? "x" : "circle")), line: { width: 1, color: "#fff" } },
             hovertemplate: "%{text}<br>confidence %{x:.1%}<br>entropy %{y:.3f}<extra></extra>" };
  }), { title: { text: "Confidence vs uncertainty — click a point to inspect", font: { size: 14 } }, margin: { l: 50, r: 10, t: 40, b: 40 },
        xaxis: { tickformat: ".0%", title: "confidence" }, yaxis: { title: "entropy" }, legend: { orientation: "h", y: -0.25 },
        shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: thr, y1: thr, line: { color: "#c62828", dash: "dash" } }] }, PLOT_CFG);
  $("#plScatter").on("plotly_click", ev => { const id = ev.points[0]?.customdata; if (id) inspect(id); });

  el.querySelectorAll(".chip").forEach(b => (b.onclick = () => { const c = b.dataset.c; S.filter.has(c) ? S.filter.delete(c) : S.filter.add(c); renderAll(); }));
  $("#onlyRef").onchange = e => { S.onlyReferred = e.target.checked; renderAll(); };
  el.querySelectorAll("th[data-k]").forEach(th => (th.onclick = () => { const k = th.dataset.k; S.sort = [k, S.sort[0] === k ? -S.sort[1] : -1]; renderAll(); }));
  el.querySelectorAll("[data-id]").forEach(n => (n.onclick = () => inspect(decodeURIComponent(n.dataset.id))));
  $("#csv").onclick = () => downloadCSV(R);
}
function inspect(id) { S.sel = id; switchTab("analyze"); renderAll(); window.scrollTo({ top: 0, behavior: "smooth" }); }

function downloadCSV(R) {
  const cls = S.cfg.classes, { thr } = ctl();
  const head = ["file", "prediction", "group", "confidence", "entropy", "epistemic_MI", `refer(H>${thr.toFixed(2)})`, ...cls];
  const esc = v => (/[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : v);
  const lines = [head.join(","), ...R.map(r => [r.cell.name, r.label, r.group, r.conf.toFixed(4), r.entropy.toFixed(4), r.mi == null ? "" : r.mi.toFixed(5), r.refer, ...r.probs.map(p => p.toFixed(4))].map(esc).join(","))];
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/csv" })), download: "cytoscreen_predictions.csv" });
  a.click(); URL.revokeObjectURL(a.href);
}

// ---------------------------------------------------------------- render: model card
function renderCard() {
  const tm = S.cfg.test_metrics || {}, ci = S.cfg.test_95CI || {};
  const names = { acc: "Accuracy", bal_acc: "Balanced accuracy", f1: "Macro-F1", kappa: "Cohen κ", mcc: "MCC", auc: "Macro AUC (OvR)", ece: "ECE (lower is better)" };
  $("#card").innerHTML = `
  <div class="card">
    <h2 style="margin-top:0">Model: ${S.cfg.model_name}</h2>
    <table><thead><tr><th>Metric</th><th>Held-out test</th><th>95% CI</th></tr></thead>
      <tbody>${Object.entries(tm).map(([k, v]) => `<tr><td>${names[k] || k}</td><td>${v.toFixed(4)}</td><td>${ci[k] || ""}</td></tr>`).join("")}</tbody></table>
    <p class="muted small">Test set split by source cluster image (no cell-level leakage); 95% CIs from a cluster bootstrap (B = 1000).</p>
  </div>
  <div class="card" style="margin-top:16px"><h3 style="margin-top:0">Cell classes</h3>
    <ul>${S.cfg.classes.map(c => { const [g, , d] = CLASS_INFO[c] || ["—", "", ""]; return `<li>${ICON[g] || ""} <b>${c}</b> (${g}) — ${d}</li>`; }).join("")}</ul></div>
  <div class="card" style="margin-top:16px"><h3 style="margin-top:0">How it works</h3>
    <p>The ResNet-50 backbone runs in your browser with ONNX Runtime Web (WebAssembly); images never leave your device.
       Test-time augmentation averages the logits of the original, horizontally and vertically flipped image.
       With \\(T\\) MC-dropout passes \\(p_t\\) (dropout \\(p=${S.cfg.drop_rate}\\) on the pooled features) and their mean \\(\\bar p\\):</p>
    <div class="tex">\\mathbb{H}[\\bar p] = -\\sum_k \\bar p_k \\log \\bar p_k \\quad\\text{(total: predictive entropy)}</div>
    <div class="tex">\\mathrm{MI} = \\mathbb{H}[\\bar p] - \\frac{1}{T}\\sum_t \\mathbb{H}[p_t] \\quad\\text{(epistemic: model uncertainty)}</div>
    <p>A cell is <b>referred</b> when \\(\\mathbb{H}[\\bar p]\\) exceeds the threshold in the sidebar. Because the head is global-average-pooling
       followed by a linear layer, Grad-CAM has a closed form (identical to the gradient computation):</p>
    <div class="tex">L^c = \\mathrm{ReLU}\\Big(\\sum_k \\alpha_k^c A^k\\Big),\\qquad \\alpha_k^c = \\frac{1}{Z}\\sum_{i,j}\\frac{\\partial y^c}{\\partial A^k_{ij}} = \\frac{W_{ck}}{Z}</div>
    <p class="muted small">Weights: layers 1–3 stored in fp16 and computed in fp32, layer 4 in fp32; probabilities agree with the PyTorch model to within 0.3 percentage points.</p>
  </div>
  <div class="warn">Research prototype trained on SIPaKMeD (4,049 single-cell crops). Not validated for clinical use.</div>`;
  const tex = () => {
    if (!window.katex) return setTimeout(tex, 200);
    $("#card").querySelectorAll(".tex").forEach(d => katex.render(d.textContent, d, { displayMode: true, throwOnError: false }));
    $("#card").querySelectorAll("p").forEach(p => { p.innerHTML = p.innerHTML.replace(/\\\((.+?)\\\)/g, (_, t) => katex.renderToString(t, { throwOnError: false })); });
  };
  tex();
}

// ---------------------------------------------------------------- wiring
function renderAll() {
  if (!S.cfg) return;
  syncLabels();
  const R = results();
  renderStrip(R);
  if ($("#tab-analyze").classList.contains("active")) renderDetail(R);
  if ($("#tab-batch").classList.contains("active")) renderBatch(R);
}
function switchTab(name) {
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("active", t.dataset.tab === name));
  document.querySelectorAll(".tabpane").forEach(p => p.classList.toggle("active", p.id === `tab-${name}`));
  renderAll();
}
document.querySelectorAll(".tab").forEach(t => (t.onclick = () => switchTab(t.dataset.tab)));
["mc", "thr", "alpha"].forEach(id => $(`#${id}`).addEventListener("input", renderAll));
["tta", "cmap"].forEach(id => $(`#${id}`).addEventListener("change", renderAll));
$("#files").addEventListener("change", e => { addFiles(e.target.files); e.target.value = ""; });
const dz = $("#dropzone");
["dragenter", "dragover"].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.add("over"); }));
["dragleave", "drop"].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.remove("over"); }));
dz.addEventListener("drop", e => addFiles(e.dataTransfer.files));
window.cytoscreen = { addFiles, state: S };  // handy for testing from the console

loadModel();
renderAll();
