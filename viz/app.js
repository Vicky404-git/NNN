(() => {
  const FALLBACK_GRAPH = {
    meta: { d_model: 8, hidden_dim: 16, seq_len: 4, w1_scale: 0.42, w2_scale: 0.38 },
    tokens: [
      { id: 116, text: "t" },
      { id: 258, text: "he·" },
      { id: 269, text: "network" },
      { id: 46,  text: "." }
    ],
    attention: [
      [1.0, null, null, null],
      [0.62, 0.38, null, null],
      [0.24, 0.31, 0.45, null],
      [0.18, 0.22, 0.27, 0.33]
    ],
    nodes: {
      X0: [0.41, -0.25, 0.78, 0.12, -0.64, 0.53, 0.09, -0.33],
      X1: [0.55, -0.10, 0.62, 0.48, -0.31, 0.71, -0.18, -0.12],
      H:  [0.82, 0.0, 0.44, 0.91, 0.0, 0.0, 0.67, 0.23, 0.0, 0.59, 0.35, 0.0, 0.74, 0.19, 0.0, 0.48],
      X2: [0.68, -0.22, 0.85, 0.39, -0.45, 0.61, 0.14, -0.29]
    },
    outputs: [
      { id: 259, text: "·the·", prob: 0.867 },
      { id: 101, text: "e",     prob: 0.036 },
      { id: 97,  text: "a",     prob: 0.034 },
      { id: 107, text: "k",     prob: 0.021 }
    ],
    Wv: Array.from({ length: 8 }, (_, r) =>
      Array.from({ length: 8 }, (_, c) => Math.sin(r * 3 + c * 5) * 0.45)
    ),
    W1_trits: Array.from({ length: 8 }, (_, r) =>
      Array.from({ length: 16 }, (_, c) => ((r * 7 + c * 3) % 3) - 1)
    ),
    W2_trits: Array.from({ length: 16 }, (_, r) =>
      Array.from({ length: 8 }, (_, c) => ((r * 5 + c * 11) % 3) - 1)
    ),
    W_head_top: Array.from({ length: 8 }, (_, r) =>
      Array.from({ length: 4 }, (_, c) => Math.cos(r * 2 + c * 4) * 0.6)
    ),
    traces: []
  };

  let graph = window.NNN_GRAPH || FALLBACK_GRAPH;
  let isLive = Boolean(window.NNN_GRAPH);

  const canvas = document.getElementById("canvas");
  const ctx = canvas.getContext("2d");

  let cam = { x: 0, y: 0, scale: 1 };
  let isDragging = false;
  let dragStart = { x: 0, y: 0 };

  let layoutNodes = [];
  let layoutEdges = [];
  let tokenBoxes = [];
  let hoveredNode = null;
  let pinnedNode = null;

  let activeTab = "graph";
  let plotMode = "grid";
  let selectedTraceIdx = 0;

  const ui = {
    chkPos: document.getElementById("chkPos"),
    chkNeg: document.getElementById("chkNeg"),
    chkZero: document.getElementById("chkZero"),
    chkDense: document.getElementById("chkDense"),
    thresh: document.getElementById("threshSlider"),
    threshVal: document.getElementById("threshVal"),
    inspector: document.getElementById("inspector"),
    statsBar: document.getElementById("statsBar"),
    tag: document.getElementById("dataSourceTag"),
    tabGraphBtn: document.getElementById("tabGraphBtn"),
    tabPlotsBtn: document.getElementById("tabPlotsBtn"),
    viewGraph: document.getElementById("viewGraph"),
    viewPlots: document.getElementById("viewPlots"),
    traceBadge: document.getElementById("traceCountBadge"),
    stepList: document.getElementById("stepList"),
    plotsGrid: document.getElementById("plotsGrid"),
    gridModeBtn: document.getElementById("gridModeBtn"),
    focusModeBtn: document.getElementById("focusModeBtn"),
    cardWidthSlider: document.getElementById("cardWidthSlider"),
    cardWidthVal: document.getElementById("cardWidthVal"),
    attnCanvas: document.getElementById("attnCanvas"),
    attnHoverReadout: document.getElementById("attnHoverReadout")
  };

  function switchTab(tab) {
    activeTab = tab;
    const isGraph = tab === "graph";
    ui.tabGraphBtn.classList.toggle("active", isGraph);
    ui.tabPlotsBtn.classList.toggle("active", !isGraph);
    ui.viewGraph.classList.toggle("hidden", !isGraph);
    ui.viewPlots.classList.toggle("hidden", isGraph);
    window.location.hash = tab;

    if (isGraph) {
      buildLayout();
      draw();
    } else {
      drawAttnMatrix();
    }
  }

  ui.tabGraphBtn.onclick = () => switchTab("graph");
  ui.tabPlotsBtn.onclick = () => switchTab("plots");
  document.getElementById("jumpToPlotsBtn").onclick = () => switchTab("plots");
  document.getElementById("jumpToGraphBtn").onclick = () => switchTab("graph");

  function updateHeaderStats() {
    ui.tag.textContent = isLive ? "LIVE C++ SNAPSHOT" : "DEMO FALLBACK";
    ui.tag.style.color = isLive ? "#10b981" : "#f59e0b";
    ui.tag.style.borderColor = isLive ? "rgba(16,185,129,0.4)" : "rgba(245,158,11,0.4)";

    let zeros = 0;
    let total = 0;
    for (const row of graph.W1_trits) {
      for (const t of row) {
        total++;
        if (t === 0) zeros++;
      }
    }
    for (const row of graph.W2_trits) {
      for (const t of row) {
        total++;
        if (t === 0) zeros++;
      }
    }
    const sparsity = total ? ((100 * zeros) / total).toFixed(1) : "0.0";
    const activeH = graph.nodes.H.filter((v) => Math.abs(v) > 1e-5).length;
    const traceCount = Array.isArray(graph.traces) ? graph.traces.length : 0;

    ui.traceBadge.textContent = String(traceCount);

    ui.statsBar.innerHTML = `
      <div class="pill">d_model: <b>${graph.meta.d_model}</b></div>
      <div class="pill">BitNet H: <b>${activeH}/${graph.meta.hidden_dim}</b></div>
      <div class="pill">Ternary Sparsity: <b>${sparsity}%</b></div>
      <div class="pill">Context Tokens: <b>${graph.tokens.length}</b></div>
    `;
  }

  // --- TAB 2: TRACE PLOTS & CAUSAL ATTENTION MATRIX ---
  function heatColor(v) {
    v = Math.max(0, Math.min(1, v));
    const stops = [
      [13, 17, 23],
      [29, 78, 216],
      [16, 185, 129],
      [253, 224, 71]
    ];
    const scaled = v * 3;
    const idx = Math.min(2, Math.floor(scaled));
    const t = scaled - idx;
    const r = Math.round(stops[idx][0] + t * (stops[idx + 1][0] - stops[idx][0]));
    const g = Math.round(stops[idx][1] + t * (stops[idx + 1][1] - stops[idx][1]));
    const b = Math.round(stops[idx][2] + t * (stops[idx + 1][2] - stops[idx][2]));
    return `rgb(${r},${g},${b})`;
  }

  let attnMeta = { cell: 16, padLeft: 72, padTop: 58, T: 0 };

  function drawAttnMatrix() {
    const mat = graph.attention || [];
    const T = mat.length;
    if (T === 0) return;

    const cell = T > 40 ? 12 : T > 24 ? 15 : 20;
    const padLeft = 74;
    const padTop = 62;
    attnMeta = { cell, padLeft, padTop, T };

    const dpr = window.devicePixelRatio || 1;
    const w = padLeft + T * cell + 20;
    const h = padTop + T * cell + 20;

    const ac = ui.attnCanvas;
    ac.width = Math.floor(w * dpr);
    ac.height = Math.floor(h * dpr);
    ac.style.width = `${w}px`;
    ac.style.height = `${h}px`;

    const actx = ac.getContext("2d");
    actx.save();
    actx.scale(dpr, dpr);
    actx.fillStyle = "#0d1117";
    actx.fillRect(0, 0, w, h);

    actx.font = "10px monospace";
    for (let j = 0; j < T; j++) {
      const lbl = String(graph.tokens[j]?.text ?? j).slice(0, 7);
      const x = padLeft + j * cell + cell / 2;
      actx.save();
      actx.translate(x, padTop - 6);
      actx.rotate(-Math.PI / 4);
      actx.fillStyle = j === T - 1 ? "#38bdf8" : "#8b949e";
      actx.textAlign = "left";
      actx.fillText(lbl, 0, 0);
      actx.restore();
    }

    for (let r = 0; r < T; r++) {
      const y = padTop + r * cell;
      const rLbl = String(graph.tokens[r]?.text ?? r).slice(0, 8);
      actx.fillStyle = r === T - 1 ? "#38bdf8" : "#8b949e";
      actx.textAlign = "right";
      actx.fillText(rLbl, padLeft - 8, y + cell - 4);

      for (let c = 0; c < T; c++) {
        const x = padLeft + c * cell;
        const val = mat[r][c];
        if (val == null) {
          actx.fillStyle = "#111622";
        } else {
          actx.fillStyle = heatColor(val);
        }
        actx.fillRect(x, y, cell - 1, cell - 1);
      }
    }
    actx.restore();
  }

  ui.attnCanvas.addEventListener("mousemove", (e) => {
    const rect = ui.attnCanvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const c = Math.floor((mx - attnMeta.padLeft) / attnMeta.cell);
    const r = Math.floor((my - attnMeta.padTop) / attnMeta.cell);

    if (r >= 0 && r < attnMeta.T && c >= 0 && c < attnMeta.T) {
      const rTok = graph.tokens[r]?.text ?? r;
      const cTok = graph.tokens[c]?.text ?? c;
      const val = graph.attention[r][c];
      ui.attnHoverReadout.textContent =
        val == null
          ? `[${rTok} -> ${cTok}] = masked`
          : `[${rTok} -> ${cTok}] = ${(val * 100).toFixed(2)}% (${val.toFixed(4)})`;
    }
  });

  function renderTracePlots() {
    const traces = Array.isArray(graph.traces) ? graph.traces : [];
    selectedTraceIdx = Math.min(selectedTraceIdx, Math.max(0, traces.length - 1));

    if (traces.length === 0) {
      ui.stepList.innerHTML = `<div class="muted-hint">No external step SVGs recorded (only emitted when context length T &gt; 12).</div>`;
      ui.plotsGrid.innerHTML = "";
      return;
    }

    ui.stepList.innerHTML = traces
      .map(
        (t, idx) => `
        <div class="step-item ${idx === selectedTraceIdx ? "active" : ""}" data-idx="${idx}">
          <span>${t.title}</span>
          <span class="muted-hint">#${idx}</span>
        </div>`
      )
      .join("");

    ui.stepList.querySelectorAll(".step-item").forEach((el) => {
      el.onclick = () => {
        selectedTraceIdx = Number(el.dataset.idx);
        renderTracePlots();
        const card = document.getElementById(`traceCard_${selectedTraceIdx}`);
        if (card) card.scrollIntoView({ behavior: "smooth", block: "nearest" });
      };
    });

    const visibleTraces =
      plotMode === "focus"
        ? [{ item: traces[selectedTraceIdx], idx: selectedTraceIdx }]
        : traces.map((item, idx) => ({ item, idx }));

    ui.plotsGrid.innerHTML = visibleTraces
      .map(
        ({ item, idx }) => `
        <div class="plot-card ${idx === selectedTraceIdx ? "highlighted" : ""}" id="traceCard_${idx}">
          <div class="plot-card-header">
            <h3>${item.title}</h3>
            <span class="muted-hint">${item.file}</span>
          </div>
          <object type="image/svg+xml" data="${item.file}"></object>
        </div>`
      )
      .join("");
  }

  ui.gridModeBtn.onclick = () => {
    plotMode = "grid";
    ui.gridModeBtn.classList.add("active-toggle");
    ui.focusModeBtn.classList.remove("active-toggle");
    renderTracePlots();
  };

  ui.focusModeBtn.onclick = () => {
    plotMode = "focus";
    ui.focusModeBtn.classList.add("active-toggle");
    ui.gridModeBtn.classList.remove("active-toggle");
    renderTracePlots();
  };

  ui.cardWidthSlider.oninput = () => {
    const px = `${ui.cardWidthSlider.value}px`;
    ui.cardWidthVal.textContent = px;
    ui.plotsGrid.style.gridTemplateColumns = `repeat(auto-fit, minmax(${px}, 1fr))`;
  };

  // --- TAB 1: CIRCUIT TOPOLOGY GRAPH ---
  function buildLayout() {
    layoutNodes = [];
    layoutEdges = [];
    tokenBoxes = [];

    const W = canvas.clientWidth || 1100;
    const H = canvas.clientHeight || 720;

    const tokCount = graph.tokens.length;
    const boxW = Math.min(82, Math.floor((W - 140) / Math.max(tokCount, 1)) - 8);
    const stripWidth = Math.min(W - 140, tokCount * (boxW + 10));
    const stripStartX = (W - stripWidth) / 2 + boxW / 2;
    const tokY = 68;

    for (let i = 0; i < tokCount; i++) {
      const x =
        tokCount === 1
          ? W / 2
          : stripStartX + (i / (tokCount - 1)) * Math.max(0, stripWidth - boxW);
      tokenBoxes.push({
        idx: i,
        x,
        y: tokY,
        w: Math.max(46, boxW),
        token: graph.tokens[i],
        isFocus: i === tokCount - 1
      });
    }

    const layers = [
      { key: "X0",  title: "1. Input Embed (X0)",  vals: graph.nodes.X0 },
      { key: "X1",  title: "2. Post-Attn (X1)",    vals: graph.nodes.X1 },
      { key: "H",   title: "3. BitNet ReLU (H)",   vals: graph.nodes.H },
      { key: "X2",  title: "4. Residual Out (X2)", vals: graph.nodes.X2 },
      { key: "OUT", title: "5. Output Probs",      vals: graph.outputs.map((o) => o.prob) }
    ];

    const marginLeft = 95;
    const marginRight = 175;
    const usableW = Math.max(680, W - marginLeft - marginRight);
    const topY = 170;
    const bottomY = Math.max(500, H - 55);

    const layerMap = {};

    layers.forEach((layer, lIdx) => {
      const x = marginLeft + (lIdx / (layers.length - 1)) * usableW;
      const count = layer.vals.length;
      const maxAbs = Math.max(0.01, ...layer.vals.map((v) => Math.abs(v)));
      layerMap[layer.key] = [];

      for (let i = 0; i < count; i++) {
        const y =
          count === 1
            ? (topY + bottomY) / 2
            : topY + (i / (count - 1)) * (bottomY - topY);

        const node = {
          id: `${layer.key}_${i}`,
          layer: layer.key,
          layerTitle: layer.title,
          index: i,
          value: layer.vals[i],
          norm: layer.vals[i] / maxAbs,
          x,
          y,
          radius: layer.key === "OUT" ? 10.5 : count > 24 ? 6.5 : 8.5,
          label:
            layer.key === "OUT"
              ? `${graph.outputs[i].text} (${(graph.outputs[i].prob * 100).toFixed(1)}%)`
              : `${layer.key}[${i}]`
        };
        layoutNodes.push(node);
        layerMap[layer.key].push(node);
      }
    });

    const D = graph.meta.d_model;
    for (let r = 0; r < D; r++) {
      for (let c = 0; c < D; c++) {
        const w = (graph.Wv && graph.Wv[r] ? graph.Wv[r][c] : 0) + (r === c ? 0.5 : 0);
        layoutEdges.push({
          from: layerMap.X0[r],
          to: layerMap.X1[c],
          weight: w,
          trit: null,
          kind: "attn",
          signal: Math.abs(layerMap.X0[r].value * w)
        });
      }
    }

    const Hdim = graph.meta.hidden_dim;
    for (let r = 0; r < D; r++) {
      for (let c = 0; c < Hdim; c++) {
        const trit = graph.W1_trits[r][c];
        layoutEdges.push({
          from: layerMap.X1[r],
          to: layerMap.H[c],
          weight: trit * graph.meta.w1_scale,
          trit,
          kind: "bitnet",
          signal: Math.abs(layerMap.X1[r].value * trit)
        });
      }
    }

    for (let r = 0; r < Hdim; r++) {
      for (let c = 0; c < D; c++) {
        const trit = graph.W2_trits[r][c];
        layoutEdges.push({
          from: layerMap.H[r],
          to: layerMap.X2[c],
          weight: trit * graph.meta.w2_scale,
          trit,
          kind: "bitnet",
          signal: Math.abs(layerMap.H[r].value * trit)
        });
      }
    }

    const outCount = layerMap.OUT.length;
    for (let d = 0; d < D; d++) {
      for (let k = 0; k < outCount; k++) {
        const w = graph.W_head_top && graph.W_head_top[d] ? graph.W_head_top[d][k] : 0;
        layoutEdges.push({
          from: layerMap.X2[d],
          to: layerMap.OUT[k],
          weight: w,
          trit: null,
          kind: "head",
          signal: Math.abs(layerMap.X2[d].value * w)
        });
      }
    }
  }

  function draw() {
    if (activeTab !== "graph") return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return;

    if (
      canvas.width !== Math.floor(rect.width * dpr) ||
      canvas.height !== Math.floor(rect.height * dpr)
    ) {
      canvas.width = Math.floor(rect.width * dpr);
      canvas.height = Math.floor(rect.height * dpr);
      buildLayout();
    }

    ctx.save();
    try {
      ctx.scale(dpr, dpr);
      ctx.fillStyle = "#0b0e14";
      ctx.fillRect(0, 0, rect.width, rect.height);

      ctx.translate(cam.x, cam.y);
      ctx.scale(cam.scale, cam.scale);

      const activeNode = pinnedNode || hoveredNode;
      const showPos = ui.chkPos.checked;
      const showNeg = ui.chkNeg.checked;
      const showZero = ui.chkZero.checked;
      const showDense = ui.chkDense.checked;
      const cutoff = parseFloat(ui.thresh.value);

      if (tokenBoxes.length > 0) {
        const focusIdx = tokenBoxes.length - 1;
        const focusBox = tokenBoxes[focusIdx];

        for (let j = 0; j <= focusIdx; j++) {
          const attnW = graph.attention[focusIdx][j];
          if (attnW == null || attnW < 0.02) continue;
          const srcBox = tokenBoxes[j];
          const midX = (srcBox.x + focusBox.x) / 2;
          const arcHeight = 20 + (focusIdx - j) * 5;

          ctx.beginPath();
          ctx.moveTo(srcBox.x, srcBox.y - 14);
          ctx.quadraticCurveTo(midX, srcBox.y - arcHeight, focusBox.x, focusBox.y - 14);
          ctx.strokeStyle = `rgba(56, 189, 248, ${Math.min(0.95, 0.2 + attnW * 1.6)})`;
          ctx.lineWidth = 1 + attnW * 4.5;
          ctx.stroke();
        }

        for (const tb of tokenBoxes) {
          const halfW = tb.w / 2;
          ctx.fillStyle = tb.isFocus ? "rgba(56, 189, 248, 0.16)" : "#111622";
          ctx.strokeStyle = tb.isFocus ? "#38bdf8" : "#1f293d";
          ctx.lineWidth = tb.isFocus ? 1.5 : 1;
          ctx.beginPath();
          ctx.roundRect(tb.x - halfW, tb.y - 14, tb.w, 26, 5);
          ctx.fill();
          ctx.stroke();

          const labelText =
            typeof tb.token === "string" ? tb.token : String(tb.token.text ?? "");
          ctx.fillStyle = tb.isFocus ? "#38bdf8" : "#cbd5e1";
          ctx.font = "11px monospace";
          ctx.textAlign = "center";
          ctx.fillText(labelText.slice(0, 9), tb.x, tb.y + 3);
        }
      }

      const seenHeaders = new Set();
      for (const n of layoutNodes) {
        if (!seenHeaders.has(n.layer)) {
          seenHeaders.add(n.layer);
          ctx.fillStyle = "#94a3b8";
          ctx.font = "bold 11px monospace";
          ctx.textAlign = "center";
          ctx.fillText(n.layerTitle, n.x, 142);
        }
      }

      for (const e of layoutEdges) {
        const isConnectedToActive =
          activeNode && (e.from === activeNode || e.to === activeNode);

        if (e.kind === "bitnet") {
          if (e.trit === 1 && !showPos) continue;
          if (e.trit === -1 && !showNeg) continue;
          if (e.trit === 0 && !showZero) continue;
          if (e.trit !== 0 && !isConnectedToActive && e.signal < cutoff) continue;
        } else {
          if (!showDense) continue;
          if (!isConnectedToActive && e.signal < cutoff) continue;
        }

        if (activeNode && !isConnectedToActive) continue;

        const dx = (e.to.x - e.from.x) * 0.48;
        ctx.beginPath();
        ctx.moveTo(e.from.x, e.from.y);
        ctx.bezierCurveTo(e.from.x + dx, e.from.y, e.to.x - dx, e.to.y, e.to.x, e.to.y);

        if (e.kind === "bitnet") {
          if (e.trit === 0) {
            ctx.strokeStyle = isConnectedToActive
              ? "rgba(100,116,139,0.4)"
              : "rgba(51,65,85,0.14)";
            ctx.lineWidth = 0.7;
          } else if (e.trit === 1) {
            const alpha = isConnectedToActive
              ? 0.88
              : Math.min(0.42, 0.1 + e.signal * 0.45);
            ctx.strokeStyle = `rgba(16, 185, 129, ${alpha})`;
            ctx.lineWidth = isConnectedToActive ? 1.8 : 0.9 + Math.min(1.4, e.signal);
          } else {
            const alpha = isConnectedToActive
              ? 0.88
              : Math.min(0.42, 0.1 + e.signal * 0.45);
            ctx.strokeStyle = `rgba(244, 63, 94, ${alpha})`;
            ctx.lineWidth = isConnectedToActive ? 1.8 : 0.9 + Math.min(1.4, e.signal);
          }
        } else {
          const alpha = isConnectedToActive
            ? 0.8
            : Math.min(0.32, 0.08 + e.signal * 0.35);
          ctx.strokeStyle =
            e.weight >= 0
              ? `rgba(56, 189, 248, ${alpha})`
              : `rgba(245, 158, 11, ${alpha})`;
          ctx.lineWidth = isConnectedToActive ? 1.6 : 0.85;
        }
        ctx.stroke();
      }

      for (const n of layoutNodes) {
        const isSelected = activeNode === n;
        const isDead = Math.abs(n.value) < 1e-5;

        ctx.beginPath();
        ctx.arc(n.x, n.y, isSelected ? n.radius + 3 : n.radius, 0, Math.PI * 2);

        if (n.layer === "OUT") {
          ctx.fillStyle = n.index === 0 ? "#10b981" : "#1e293b";
        } else if (isDead) {
          ctx.fillStyle = "#0f172a";
        } else if (n.value >= 0) {
          const g = Math.min(1, 0.3 + Math.abs(n.norm) * 0.7);
          ctx.fillStyle = `rgba(16, 185, 129, ${g})`;
        } else {
          const r = Math.min(1, 0.3 + Math.abs(n.norm) * 0.7);
          ctx.fillStyle = `rgba(244, 63, 94, ${r})`;
        }

        ctx.fill();
        ctx.lineWidth = isSelected ? 2.5 : 1.2;
        ctx.strokeStyle = isSelected ? "#ffffff" : isDead ? "#334155" : "#94a3b8";
        ctx.stroke();

        if (n.layer === "OUT") {
          ctx.fillStyle = n.index === 0 ? "#10b981" : "#cbd5e1";
          ctx.font = n.index === 0 ? "bold 12px monospace" : "11px monospace";
          ctx.textAlign = "left";
          ctx.fillText(n.label, n.x + 16, n.y + 4);
        }
      }
    } finally {
      ctx.restore();
    }
  }

  function updateInspector(node) {
    if (!node) {
      ui.inspector.innerHTML = `<div class="muted-hint">Hover or click any neuron node to isolate its incoming and outgoing branches.</div>`;
      return;
    }

    const incoming = layoutEdges.filter((e) => e.to === node && e.trit !== 0);
    const outgoing = layoutEdges.filter((e) => e.from === node && e.trit !== 0);

    const posIn = incoming.filter((e) => (e.trit ?? e.weight) > 0).length;
    const negIn = incoming.filter((e) => (e.trit ?? e.weight) < 0).length;
    const posOut = outgoing.filter((e) => (e.trit ?? e.weight) > 0).length;
    const negOut = outgoing.filter((e) => (e.trit ?? e.weight) < 0).length;

    const topConns = [...incoming, ...outgoing]
      .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight))
      .slice(0, 12);

    ui.inspector.innerHTML = `
      <div class="inspector-title">${node.label}</div>
      <div>Layer: <b>${node.layerTitle}</b></div>
      <div>Activation: <b>${node.value.toFixed(5)}</b></div>
      <div class="inspector-counts">
        In: <span class="text-pos">+${posIn}</span> / <span class="text-neg">-${negIn}</span> ·
        Out: <span class="text-pos">+${posOut}</span> / <span class="text-neg">-${negOut}</span>
      </div>
      <div class="section-title" style="margin-top:8px;">Strongest Branches</div>
      ${topConns
        .map((c) => {
          const dir = c.to === node ? `← ${c.from.label}` : `→ ${c.to.label}`;
          const valStr =
            c.trit !== null ? (c.trit > 0 ? "+1 ADD" : "-1 SUB") : c.weight.toFixed(3);
          const col = (c.trit ?? c.weight) >= 0 ? "#10b981" : "#f43f5e";
          return `<div class="conn-item"><span>${dir}</span><span style="color:${col}">${valStr}</span></div>`;
        })
        .join("")}
    `;
  }

  function screenToWorld(mx, my) {
    return {
      x: (mx - cam.x) / cam.scale,
      y: (my - cam.y) / cam.scale
    };
  }

  function findNodeAt(mx, my) {
    const pt = screenToWorld(mx, my);
    for (const n of layoutNodes) {
      const dx = pt.x - n.x;
      const dy = pt.y - n.y;
      if (dx * dx + dy * dy <= (n.radius + 5) * (n.radius + 5)) return n;
    }
    return null;
  }

  canvas.addEventListener("mousemove", (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    if (isDragging) {
      cam.x = mx - dragStart.x;
      cam.y = my - dragStart.y;
      draw();
      return;
    }

    const hit = findNodeAt(mx, my);
    if (hit !== hoveredNode) {
      hoveredNode = hit;
      if (!pinnedNode) updateInspector(hoveredNode);
      draw();
    }
  });

  canvas.addEventListener("mousedown", (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const hit = findNodeAt(mx, my);

    if (hit) {
      pinnedNode = pinnedNode === hit ? null : hit;
      updateInspector(pinnedNode || hoveredNode);
      draw();
    } else {
      isDragging = true;
      dragStart = { x: mx - cam.x, y: my - cam.y };
    }
  });

  window.addEventListener("mouseup", () => {
    isDragging = false;
  });

  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const zoom = e.deltaY < 0 ? 1.12 : 0.89;
      const newScale = Math.max(0.35, Math.min(4.0, cam.scale * zoom));

      cam.x = mx - (mx - cam.x) * (newScale / cam.scale);
      cam.y = my - (my - cam.y) * (newScale / cam.scale);
      cam.scale = newScale;
      draw();
    },
    { passive: false }
  );

  document.getElementById("resetViewBtn").onclick = () => {
    cam = { x: 0, y: 0, scale: 1 };
    draw();
  };

  document.getElementById("clearSelBtn").onclick = () => {
    pinnedNode = null;
    hoveredNode = null;
    updateInspector(null);
    draw();
  };

  window.addEventListener("keydown", (e) => {
    if (e.key === "r" || e.key === "R") {
      cam = { x: 0, y: 0, scale: 1 };
      draw();
    }
    if (e.key === "Escape") {
      pinnedNode = null;
      updateInspector(null);
      draw();
    }
  });

  [ui.chkPos, ui.chkNeg, ui.chkZero, ui.chkDense].forEach((el) => {
    el.onchange = draw;
  });

  ui.thresh.oninput = () => {
    ui.threshVal.textContent = parseFloat(ui.thresh.value).toFixed(2);
    draw();
  };

  document.getElementById("fileInput").addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (ev) => {
      try {
        let txt = ev.target.result.trim();
        if (txt.includes("window.NNN_GRAPH")) {
          txt = txt
            .replace(/^[\s\S]*?window\.NNN_GRAPH\s*=\s*/, "")
            .replace(/;\s*$/, "");
        }
        graph = JSON.parse(txt);
        isLive = true;
        pinnedNode = null;
        hoveredNode = null;
        updateHeaderStats();
        buildLayout();
        draw();
        drawAttnMatrix();
        renderTracePlots();
      } catch (err) {
        alert("Could not parse graph file: " + err.message);
      }
    };
    reader.readAsText(file);
  });

  window.addEventListener("resize", () => {
    buildLayout();
    draw();
  });

  updateHeaderStats();
  buildLayout();
  renderTracePlots();

  if (window.location.hash === "#plots") {
    switchTab("plots");
  } else {
    draw();
  }
})();
