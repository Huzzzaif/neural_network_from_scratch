"""
Build a self-contained web page for drawing digits (0-9) and predicting them,
with a live view of the hidden neurons firing and in-browser training.

    python3 build_frontend.py     ->  writes digit_draw.html

The trained weights (from neural_network.py) and a JavaScript copy of our
forward/backprop are baked directly into one HTML file -- open it in a browser,
no server needed.
"""

import json
import numpy as np

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__PAGETITLE__</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body {
    margin: 0; min-height: 100vh; display: flex; align-items: flex-start;
    justify-content: center; gap: 32px; flex-wrap: wrap; padding: 32px;
    font-family: -apple-system, system-ui, sans-serif;
    background: #0d1117; color: #e6edf3;
  }
  h1 { font-size: 18px; font-weight: 600; margin: 0 0 4px; }
  h2 { font-size: 13px; font-weight: 600; margin: 0 0 8px; color: #c9d1d9; }
  .sub { font-size: 12px; color: #8b949e; margin: 0 0 12px; max-width: 260px; }
  #pad {
    background: #000; border-radius: 12px; cursor: crosshair;
    touch-action: none; border: 1px solid #30363d;
  }
  .buttons { margin-top: 14px; display: flex; gap: 10px; }
  button {
    font: inherit; font-size: 14px; padding: 8px 16px; border-radius: 8px;
    border: 1px solid #30363d; background: #21262d; color: #e6edf3; cursor: pointer;
  }
  button:hover { background: #30363d; }
  .col { max-width: 320px; }
  .guess { font-size: 15px; color: #8b949e; margin-bottom: 12px; }
  .guess b { font-size: 40px; color: #58a6ff; display: block; line-height: 1.05; word-break: break-word; }
  .bar-row { display: flex; align-items: center; gap: 10px; margin: 5px 0; font-variant-numeric: tabular-nums; }
  .bar-row .digit { width: 58px; text-align: left; color: #8b949e; font-size: 12px;
                    white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .bar-track { flex: 1; height: 16px; background: #161b22; border-radius: 4px; overflow: hidden; }
  .bar-fill { height: 100%; width: 0; background: #388bfd; transition: width 0.1s ease; }
  .bar-row.top .bar-fill { background: #58a6ff; }
  .bar-row .pct { width: 44px; text-align: right; color: #8b949e; font-size: 12px; }
  .preview-wrap { margin-top: 20px; font-size: 12px; color: #8b949e; }
  #preview { image-rendering: pixelated; width: 84px; height: 84px; background: #000;
             border-radius: 6px; border: 1px solid #30363d; margin-top: 6px; }
  /* The live hidden-layer grid */
  #neurons { display: grid; grid-template-columns: repeat(8, 1fr); gap: 6px; width: 300px; }
  .ncell {
    border: 1px solid #30363d; border-radius: 4px; line-height: 0;
    opacity: 0.2; transition: opacity 0.08s ease, box-shadow 0.08s ease, border-color 0.08s ease;
  }
  .ncell canvas { image-rendering: pixelated; width: 100%; height: auto; border-radius: 3px; }
  .ncell:hover { border-color: #58a6ff !important; cursor: pointer; }
  /* Selected-neuron vote panel */
  #detail { margin-top: 16px; }
  #detailTitle { font-size: 12px; color: #c9d1d9; margin-bottom: 8px; }
  #detailTitle b { color: #58a6ff; }
  .vrow { display: flex; align-items: center; gap: 8px; margin: 3px 0; font-variant-numeric: tabular-nums; }
  .vrow .d { width: 54px; text-align: left; color: #8b949e; font-size: 11px;
             white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .vrow.win .d { color: #58a6ff; font-weight: 700; }
  .vtrack { flex: 1; height: 12px; background: #161b22; border-radius: 3px; position: relative; }
  .vtrack .center { position: absolute; left: 50%; top: -2px; bottom: -2px; width: 1px; background: #484f58; }
  .vfill { position: absolute; top: 0; bottom: 0; border-radius: 2px; }
  .vrow .w { width: 74px; text-align: right; color: #8b949e; font-size: 11px; }
  #teach { display: flex; flex-wrap: wrap; gap: 6px; }
  .teachbtn { min-width: 34px; padding: 8px 10px; text-align: center; font-weight: 600; }
  .teachbtn:hover { background: #1f6feb; border-color: #1f6feb; }
  #trainInfo { font-size: 12px; color: #8b949e; margin-top: 10px; min-height: 16px; max-width: 300px; }
  #trainInfo b { color: #58a6ff; }
  #top3 { font-size: 13px; margin: -4px 0 14px; }
  #top3 .t { margin-right: 12px; white-space: nowrap; }
</style>
</head>
<body>
  <div class="col">
    <h1>__H1__</h1>
    <p class="sub">__SUB1__</p>
    <canvas id="pad" width="280" height="280"></canvas>
    <div class="buttons"><button id="clear">Clear</button></div>
    <div class="preview-wrap">
      What the network sees (28&times;28):
      <br><canvas id="preview" width="28" height="28"></canvas>
    </div>
  </div>

  <div class="col">
    <h2>Hidden neurons &mdash; showing __NHIDDEN__ (feature detectors)</h2>
    <p class="sub">Each tile is one neuron's learned pattern. It <b>glows blue</b>
       in proportion to how strongly it fires for your current drawing. Dim = silent.</p>
    <div id="neurons"></div>
    <div id="detail">
      <div id="detailTitle">Hover a neuron to see its votes.</div>
      <div id="votes"></div>
    </div>
  </div>

  <div class="col">
    <h2>Output</h2>
    <div class="guess">Best guess:<b id="big">&ndash;</b></div>
    <div id="top3"></div>
    <div id="bars"></div>

    <h2 style="margin-top:24px">Teach it (live training)</h2>
    <p class="sub" style="max-width:300px">__TEACHHINT__</p>
    <div id="teach"></div>
    <div id="trainInfo"></div>
    <button id="reset" style="margin-top:12px">Reset weights</button>
  </div>

<script>
const MODEL = __MODEL__;
const LABELS = __LABELS__;                       // class names (digits or doodle words)
const HIDDEN = MODEL.b1.length, OUT = MODEL.b2.length;
const GRID_N = Math.min(HIDDEN, 96);             // how many neuron tiles to show

// Keep MODEL as pristine Python-trained weights; work on COPIES so in-browser
// training can modify them while "Reset" restores the originals.
let W1, b1, W2, b2;
function loadWeightsFromModel() {
  W1 = MODEL.W1.map(r => r.slice());   // 784 x HIDDEN
  b1 = MODEL.b1.slice();               // HIDDEN
  W2 = MODEL.W2.map(r => r.slice());   // HIDDEN x OUT
  b2 = MODEL.b2.slice();               // OUT
}
loadWeightsFromModel();

// ---- Forward pass -- identical math to our Python network.
function forward(inp) {
  const h = new Float32Array(HIDDEN);
  for (let j = 0; j < HIDDEN; j++) {
    let s = b1[j];
    for (let i = 0; i < 784; i++) s += inp[i] * W1[i][j];
    h[j] = s > 0 ? s : 0;                 // ReLU
  }
  const o = new Float32Array(OUT);
  let mx = -1e9;
  for (let k = 0; k < OUT; k++) {
    let s = b2[k];
    for (let j = 0; j < HIDDEN; j++) s += h[j] * W2[j][k];
    o[k] = s; if (s > mx) mx = s;
  }
  let sum = 0;                            // softmax
  for (let k = 0; k < OUT; k++) { o[k] = Math.exp(o[k] - mx); sum += o[k]; }
  for (let k = 0; k < OUT; k++) o[k] /= sum;
  return { hidden: h, probs: o };
}

// ---- Hidden-neuron tiles: each neuron's 784 weights reshaped to 28x28.
const neuronCells = [], neuronCtx = [];
function paintNeuron(j) {
  let lo = 1e9, hi = -1e9;
  for (let i = 0; i < 784; i++) { const v = W1[i][j]; if (v < lo) lo = v; if (v > hi) hi = v; }
  const cx = neuronCtx[j]; const im = cx.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const t = (W1[i][j] - lo) / (hi - lo + 1e-9);
    const v = Math.round(t * 255);
    im.data[i * 4] = v; im.data[i * 4 + 1] = v; im.data[i * 4 + 2] = v; im.data[i * 4 + 3] = 255;
  }
  cx.putImageData(im, 0, 0);
}
function repaintAllNeurons() { for (let j = 0; j < GRID_N; j++) paintNeuron(j); }
(function buildNeuronGrid() {
  const grid = document.getElementById('neurons');
  for (let j = 0; j < GRID_N; j++) {
    const c = document.createElement('canvas'); c.width = 28; c.height = 28;
    neuronCtx.push(c.getContext('2d'));
    const cell = document.createElement('div'); cell.className = 'ncell';
    cell.appendChild(c);
    cell.addEventListener('mouseenter', () => { selected = j; userPinned = true; renderVotes(j); });
    grid.appendChild(cell); neuronCells.push(cell);
  }
  repaintAllNeurons();
})();

// ---- Selected-neuron vote panel ----
let selected = 0, userPinned = false, lastHidden = new Float32Array(HIDDEN);

const votesEl = document.getElementById('votes');
for (let k = 0; k < OUT; k++) {
  votesEl.insertAdjacentHTML('beforeend',
    '<div class="vrow" id="vrow' + k + '"><span class="d">' + LABELS[k] +
    '</span><div class="vtrack"><div class="center"></div>' +
    '<div class="vfill" id="vfill' + k + '"></div></div>' +
    '<span class="w" id="vw' + k + '"></span></div>');
}

function renderVotes(j) {
  const h = lastHidden[j];
  document.getElementById('detailTitle').innerHTML =
    'Neuron <b>#' + j + '</b> &mdash; firing <b>' + h.toFixed(2) + '</b> right now.' +
    '<br><span style="color:#8b949e">Its vote per class (blue = for, red = against):</span>';
  let maxAbs = 1e-6;
  for (let k = 0; k < OUT; k++) maxAbs = Math.max(maxAbs, Math.abs(W2[j][k]));
  let win = 0; for (let k = 1; k < OUT; k++) if (h * W2[j][k] > h * W2[j][win]) win = k;
  for (let k = 0; k < OUT; k++) {
    const w = W2[j][k];
    const half = 50 * Math.abs(w / maxAbs);
    const fill = document.getElementById('vfill' + k);
    if (w >= 0) { fill.style.left = '50%'; fill.style.width = half + '%'; fill.style.background = '#388bfd'; }
    else { fill.style.left = (50 - half) + '%'; fill.style.width = half + '%'; fill.style.background = '#f85149'; }
    document.getElementById('vw' + k).textContent =
      w.toFixed(2) + (h > 0 ? '  (' + (h * w >= 0 ? '+' : '') + (h * w).toFixed(2) + ')' : '');
    document.getElementById('vrow' + k).classList.toggle('win', h > 0.01 && k === win);
  }
}

function showActivations(hidden) {
  let mx = 1e-6;
  for (let j = 0; j < GRID_N; j++) if (hidden[j] > mx) mx = hidden[j];
  for (let j = 0; j < GRID_N; j++) {
    const t = hidden[j] / mx;
    const cell = neuronCells[j];
    cell.style.opacity = (0.18 + 0.82 * t).toFixed(2);
    cell.style.boxShadow = t > 0.03 ? '0 0 ' + Math.round(t * 18) + 'px rgba(88,166,255,' + t.toFixed(2) + ')' : 'none';
    cell.style.borderColor = t > 0.03 ? 'rgba(88,166,255,' + (0.3 + 0.7 * t).toFixed(2) + ')' : '#30363d';
  }
}

// ---- Drawing pad ----
const canvas = document.getElementById('pad');
const ctx = canvas.getContext('2d', { willReadFrequently: true });
const SIZE = 280;
function clearPad() {
  ctx.fillStyle = '#000'; ctx.fillRect(0, 0, SIZE, SIZE);
  document.getElementById('big').textContent = '–';
  document.getElementById('top3').innerHTML = '';
  drawBars(new Float32Array(OUT));
  lastHidden = new Float32Array(HIDDEN);
  showActivations(lastHidden);
  const pctx = document.getElementById('preview').getContext('2d');
  pctx.fillStyle = '#000'; pctx.fillRect(0, 0, 28, 28);
}
ctx.strokeStyle = '#fff'; ctx.lineWidth = 22; ctx.lineCap = 'round'; ctx.lineJoin = 'round';

let drawing = false, lastX = 0, lastY = 0;
function pos(e) {
  const r = canvas.getBoundingClientRect();
  return [(e.clientX - r.left) * (SIZE / r.width), (e.clientY - r.top) * (SIZE / r.height)];
}
canvas.addEventListener('pointerdown', e => {
  drawing = true; [lastX, lastY] = pos(e);
  ctx.beginPath(); ctx.moveTo(lastX, lastY); ctx.lineTo(lastX + 0.1, lastY); ctx.stroke();
  predict();
});
canvas.addEventListener('pointermove', e => {
  if (!drawing) return;
  const [x, y] = pos(e);
  ctx.beginPath(); ctx.moveTo(lastX, lastY); ctx.lineTo(x, y); ctx.stroke();
  [lastX, lastY] = [x, y];
  predict();
});
window.addEventListener('pointerup', () => { drawing = false; });
document.getElementById('clear').addEventListener('click', clearPad);

// ---- Turn the drawing into a 784-vector (crop, scale to 20px, center of mass) ----
function getInput() {
  const src = ctx.getImageData(0, 0, SIZE, SIZE).data;
  let minX = SIZE, minY = SIZE, maxX = -1, maxY = -1;
  for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
    if (src[(y * SIZE + x) * 4] > 20) {
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
    }
  }
  if (maxX < 0) return null;
  const bw = maxX - minX + 1, bh = maxY - minY + 1;
  const scale = 20 / Math.max(bw, bh);
  const nw = Math.max(1, Math.round(bw * scale)), nh = Math.max(1, Math.round(bh * scale));

  const tmp = document.createElement('canvas'); tmp.width = 28; tmp.height = 28;
  const tctx = tmp.getContext('2d');
  tctx.fillStyle = '#000'; tctx.fillRect(0, 0, 28, 28);
  tctx.imageSmoothingEnabled = true;
  const offx = Math.floor((28 - nw) / 2), offy = Math.floor((28 - nh) / 2);
  tctx.drawImage(canvas, minX, minY, bw, bh, offx, offy, nw, nh);

  const d = tctx.getImageData(0, 0, 28, 28).data;
  const g = new Float32Array(784);
  let sum = 0, cx = 0, cy = 0;
  for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
    const v = d[(y * 28 + x) * 4]; g[y * 28 + x] = v; sum += v; cx += x * v; cy += y * v;
  }
  if (sum > 0) { cx /= sum; cy /= sum; }
  const sx = Math.round(13.5 - cx), sy = Math.round(13.5 - cy);

  const out = new Float32Array(784);
  for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
    const nx = x + sx, ny = y + sy;
    if (nx >= 0 && nx < 28 && ny >= 0 && ny < 28) out[ny * 28 + nx] = g[y * 28 + x] / 255;
  }
  drawPreview(out);
  return out;
}

function drawPreview(inp) {
  const pctx = document.getElementById('preview').getContext('2d');
  const im = pctx.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const v = Math.round(inp[i] * 255);
    im.data[i * 4] = v; im.data[i * 4 + 1] = v; im.data[i * 4 + 2] = v; im.data[i * 4 + 3] = 255;
  }
  pctx.putImageData(im, 0, 0);
}

// ---- Prediction + UI ----
function predict() {
  const inp = getInput();
  if (!inp) return;
  const { hidden, probs } = forward(inp);
  lastHidden = hidden;
  showActivations(hidden);
  if (!userPinned) {
    let top = 0; for (let j = 1; j < GRID_N; j++) if (hidden[j] > hidden[top]) top = j;
    selected = top;
  }
  renderVotes(selected);
  let best = 0;
  for (let k = 1; k < OUT; k++) if (probs[k] > probs[best]) best = k;
  document.getElementById('big').textContent = LABELS[best];
  drawBars(probs, best);

  // Top-3 guesses (useful when there are many classes and it's unsure).
  const order = Array.from({ length: OUT }, (_, k) => k).sort((a, b) => probs[b] - probs[a]);
  document.getElementById('top3').innerHTML = order.slice(0, 3).map((k, i) =>
    '<span class="t" style="color:' + (i === 0 ? '#58a6ff' : '#8b949e') + '">' +
    (i + 1) + '. ' + LABELS[k] + ' ' + Math.round(probs[k] * 100) + '%</span>').join('');
}

// ---- ONE training step: forward -> loss -> backward -> update, on ONE image.
function trainStep(inp, label, lr) {
  const z1 = new Float32Array(HIDDEN), a1 = new Float32Array(HIDDEN);
  for (let j = 0; j < HIDDEN; j++) {
    let s = b1[j];
    for (let i = 0; i < 784; i++) s += inp[i] * W1[i][j];
    z1[j] = s; a1[j] = s > 0 ? s : 0;
  }
  const z2 = new Float32Array(OUT); let mx = -1e9;
  for (let k = 0; k < OUT; k++) {
    let s = b2[k];
    for (let j = 0; j < HIDDEN; j++) s += a1[j] * W2[j][k];
    z2[k] = s; if (s > mx) mx = s;
  }
  const a2 = new Float32Array(OUT); let sum = 0;
  for (let k = 0; k < OUT; k++) { a2[k] = Math.exp(z2[k] - mx); sum += a2[k]; }
  for (let k = 0; k < OUT; k++) a2[k] /= sum;
  const loss = -Math.log(a2[label] + 1e-9);

  const dz2 = new Float32Array(OUT);
  for (let k = 0; k < OUT; k++) dz2[k] = a2[k] - (k === label ? 1 : 0);
  const dz1 = new Float32Array(HIDDEN);
  for (let j = 0; j < HIDDEN; j++) {
    if (z1[j] > 0) { let s = 0; for (let k = 0; k < OUT; k++) s += dz2[k] * W2[j][k]; dz1[j] = s; }
  }
  for (let j = 0; j < HIDDEN; j++) for (let k = 0; k < OUT; k++) W2[j][k] -= lr * a1[j] * dz2[k];
  for (let k = 0; k < OUT; k++) b2[k] -= lr * dz2[k];
  for (let i = 0; i < 784; i++) for (let j = 0; j < HIDDEN; j++) W1[i][j] -= lr * inp[i] * dz1[j];
  for (let j = 0; j < HIDDEN; j++) b1[j] -= lr * dz1[j];
  return loss;
}

const TRAIN_STEPS = 6, TRAIN_LR = 0.08;
function teach(label) {
  const inp = getInput();
  if (!inp) { document.getElementById('trainInfo').textContent = 'Draw something first, then teach.'; return; }
  const before = trainStep(inp, label, 0);
  let after = before;
  for (let s = 0; s < TRAIN_STEPS; s++) after = trainStep(inp, label, TRAIN_LR);
  repaintAllNeurons();
  predict();
  document.getElementById('trainInfo').innerHTML =
    'Trained on &ldquo;' + LABELS[label] + '&rdquo; &times;' + TRAIN_STEPS +
    '. Loss ' + before.toFixed(2) + ' &rarr; <b>' + after.toFixed(2) + '</b> (lower = it now agrees).';
}

const teachEl = document.getElementById('teach');
for (let k = 0; k < OUT; k++) {
  const btn = document.createElement('button');
  btn.className = 'teachbtn'; btn.textContent = LABELS[k];
  btn.addEventListener('click', () => teach(k));
  teachEl.appendChild(btn);
}
document.getElementById('reset').addEventListener('click', () => {
  loadWeightsFromModel(); repaintAllNeurons(); predict();
  document.getElementById('trainInfo').textContent = 'Weights reset to the original trained network.';
});

const barsEl = document.getElementById('bars');
for (let k = 0; k < OUT; k++) {
  barsEl.insertAdjacentHTML('beforeend',
    '<div class="bar-row" id="row' + k + '"><span class="digit" title="' + LABELS[k] + '">' + LABELS[k] +
    '</span><div class="bar-track"><div class="bar-fill" id="fill' + k +
    '"></div></div><span class="pct" id="pct' + k + '">0%</span></div>');
}
function drawBars(probs, best) {
  for (let k = 0; k < OUT; k++) {
    document.getElementById('fill' + k).style.width = (probs[k] * 100) + '%';
    document.getElementById('pct' + k).textContent = Math.round(probs[k] * 100) + '%';
    document.getElementById('row' + k).classList.toggle('top', k === best);
  }
}

clearPad();
</script>
</body>
</html>
"""


def build():
    data = np.load("model_weights.npz")
    labels = [str(i) for i in range(10)]           # the 10 digits, 0-9

    model = {
        "W1": np.round(data["W1"], 4).tolist(),
        "b1": np.round(data["b1"], 4).tolist(),
        "W2": np.round(data["W2"], 4).tolist(),
        "b2": np.round(data["b2"], 4).tolist(),
    }
    n_hidden = len(data["b1"])
    grid_shown = min(n_hidden, 96)

    html = (HTML
            .replace("__MODEL__", json.dumps(model))
            .replace("__LABELS__", json.dumps(labels))
            .replace("__PAGETITLE__", "Draw a Digit -- Live Neural Network")
            .replace("__H1__", "Draw a digit (0&ndash;9)")
            .replace("__SUB1__", "Drag with your mouse. Watch the network respond live.")
            .replace("__NHIDDEN__", f"{grid_shown} of {n_hidden}")
            .replace("__TEACHHINT__", "Draw a digit, then click the correct answer. The network "
                     "runs backprop and updates its own weights &mdash; watch the neuron tiles change."))

    # Write both names: digit_draw.html to open locally, and index.html so the
    # same page is served at the root of GitHub Pages.
    for name in ("digit_draw.html", "index.html"):
        with open(name, "w") as f:
            f.write(html)
    print(f"Wrote digit_draw.html and index.html ({len(html) // 1024} KB each).")


if __name__ == "__main__":
    build()
