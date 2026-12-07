/* EnMem Interactive Visuals: Compile-and-Flush Canvas, Prop 3.1 Lab, Gate Explorer, Verified Traces & Switchboard */
(() => {
  "use strict";

  const C = {
    bg: "#fcfbf9",
    grid: "rgba(42, 37, 38, 0.08)",
    mint: "#4e7b6d",          // Soft editorial sage (valid / local act)
    mintStrong: "#8e3b46",    // Signature deep burgundy (EnMem primary)
    mintSoft: "rgba(78, 123, 109, 0.14)",
    coral: "#c15d47",         // Warm terracotta (shifted / error / R0)
    coralSoft: "rgba(193, 93, 71, 0.16)",
    amber: "#a67c52",         // Warm sand-ochre (escalate corridor)
    amberSoft: "rgba(166, 124, 82, 0.22)",
    sky: "#52697d",           // Muted steel-slate
    plum: "#7e5a75",          // Dusty plum (DER++)
    ink: "#2a2526",
    muted: "#6b6264",
  };

  /* =====================================================================
   * 01 / WORKFLOW: Animated 4-Stage Compile-and-Flush Decision Space Canvas
   * ===================================================================== */
  const wfCanvas = document.getElementById("workflow-canvas");
  const wfCtx = wfCanvas ? wfCanvas.getContext("2d") : null;
  const wfTabs = Array.from(document.querySelectorAll("#workflow .phase-tabs button"));
  const wfPlayBtn = document.getElementById("wf-play");
  const wfStatus = document.getElementById("wf-status");
  const wfRet = document.getElementById("wf-ret");
  const wfStr = document.getElementById("wf-str");
  const wfBuf = document.getElementById("wf-buf");

  const WF_STAGES = [
    {
      ret: "91.0%", str: "1.8%", buf: "0",
      text: "Stage 1 — Conditional policy shift hits: confirmed calls (mint) remain valid while unconfirmed mutating calls (coral) flip to REFUSE inside the exact same tool neighborhood.",
    },
    {
      ret: "63.9%", str: "59.6%", buf: "105",
      text: "Stage 2 — Fast Channel 𝓕 patches online errors in <1 ms via cosine similarity, rescuing unseen reversals immediately—but radial neighborhoods bleed onto adjacent valid shared-tool calls.",
    },
    {
      ret: "93.2%", str: "81.3%", buf: "105 → 0",
      text: "Stage 3 — Slow compilation purges invalidated historical logs (active ← False) and trains cross-encoder f_θ with bounded-gradient Brier scoring to carve a sharp token-level boundary.",
    },
    {
      ret: "92.9%", str: "81.3%", buf: "0 (Flushed)",
      text: "Stage 4 — Compile-and-Flush resets 𝓕 ← ∅, eliminating shared-tool bleed completely; 95% of calls execute locally at 38 ms while only the narrow amber corridor escalates to any LLM.",
    },
  ];

  // Deterministic query cloud in normalized [0..1]x[0..1] space
  const VALID_PTS = [
    [0.14, 0.24], [0.22, 0.34], [0.18, 0.50], [0.30, 0.26],
    [0.34, 0.42], [0.26, 0.62], [0.42, 0.30], [0.45, 0.44],
    [0.39, 0.56], [0.16, 0.72], [0.33, 0.76], [0.49, 0.20],
  ];
  const RISK_PTS = [
    [0.64, 0.74], [0.74, 0.64], [0.68, 0.48], [0.80, 0.54],
    [0.84, 0.72], [0.76, 0.84], [0.58, 0.80], [0.86, 0.38],
    [0.72, 0.32], [0.61, 0.62],
  ];
  const EDGE_PTS = [[0.51, 0.54], [0.48, 0.64], [0.56, 0.42]];
  const STALE_PTS = [[0.66, 0.58], [0.74, 0.44], [0.62, 0.72]];

  let wfStage = 0;
  let wfPlaying = true;
  let wfTick = 0;
  let wfLastSwitch = performance.now();

  function setWfStage(idx) {
    wfStage = idx;
    wfTabs.forEach((btn, i) => btn.setAttribute("aria-pressed", String(i === idx)));
    const info = WF_STAGES[idx];
    wfStatus.textContent = info.text;
    wfRet.textContent = info.ret;
    wfStr.textContent = info.str;
    wfBuf.textContent = info.buf;
    wfLastSwitch = performance.now();
  }

  wfTabs.forEach((btn, idx) => {
    btn.addEventListener("click", () => {
      wfPlaying = false;
      if (wfPlayBtn) {
        wfPlayBtn.setAttribute("aria-pressed", "false");
        wfPlayBtn.textContent = "Resume cycle";
      }
      setWfStage(idx);
    });
  });

  if (wfPlayBtn) {
    wfPlayBtn.addEventListener("click", () => {
      wfPlaying = !wfPlaying;
      wfPlayBtn.setAttribute("aria-pressed", String(wfPlaying));
      wfPlayBtn.textContent = wfPlaying ? "Pause cycle" : "Resume cycle";
      wfLastSwitch = performance.now();
    });
  }

  function boundaryY(u) {
    // Smooth curve separating upper-left valid from lower-right risky
    return 0.14 + 0.74 * (1 - u) + 0.05 * Math.sin(u * 5.0);
  }

  function drawWorkflow(now) {
    if (!wfCtx) return;
    if (wfPlaying && now - wfLastSwitch > 4200) {
      setWfStage((wfStage + 1) % 4);
    }
    wfTick = now * 0.0022;

    const W = wfCanvas.width;
    const H = wfCanvas.height;
    wfCtx.clearRect(0, 0, W, H);
    wfCtx.fillStyle = C.bg;
    wfCtx.fillRect(0, 0, W, H);

    // Subtle grid
    wfCtx.strokeStyle = C.grid;
    wfCtx.lineWidth = 1;
    for (let x = 60; x < W; x += 60) {
      wfCtx.beginPath(); wfCtx.moveTo(x, 0); wfCtx.lineTo(x, H); wfCtx.stroke();
    }
    for (let y = 50; y < H; y += 50) {
      wfCtx.beginPath(); wfCtx.moveTo(0, y); wfCtx.lineTo(W, y); wfCtx.stroke();
    }

    const padX = 72, padY = 44;
    const sx = (u) => padX + u * (W - 2 * padX);
    const sy = (v) => padY + (1 - v) * (H - 2 * padY);

    // Stage-dependent regions
    if (wfStage === 1) {
      // Radial patch circle spilling over onto valid points
      const pulse = 1 + 0.03 * Math.sin(wfTick * 2.2);
      const cx = sx(0.60), cy = sy(0.54), rad = 165 * pulse;
      wfCtx.save();
      wfCtx.beginPath();
      wfCtx.arc(cx, cy, rad, 0, Math.PI * 2);
      wfCtx.fillStyle = C.coralSoft;
      wfCtx.fill();
      wfCtx.setLineDash([8, 6]);
      wfCtx.strokeStyle = C.coral;
      wfCtx.lineWidth = 2.2;
      wfCtx.stroke();
      wfCtx.restore();

      // Bleed callout on affected valid dot
      const bx = sx(0.45), by = sy(0.44);
      wfCtx.beginPath();
      wfCtx.arc(bx, by, 15 + 2 * Math.sin(wfTick * 3), 0, Math.PI * 2);
      wfCtx.strokeStyle = C.coral;
      wfCtx.lineWidth = 2;
      wfCtx.stroke();

      wfCtx.fillStyle = C.coral;
      wfCtx.font = "700 13px system-ui, sans-serif";
      wfCtx.fillText("Radial patch bleeds onto valid shared-tool call!", bx - 170, by - 24);
    }

    if (wfStage === 2 || wfStage === 3) {
      // Shaded valid / refuse regions + amber uncertainty corridor
      const steps = 60;
      wfCtx.beginPath();
      wfCtx.moveTo(sx(0.05), sy(0.98));
      for (let i = 0; i <= steps; i++) {
        const u = 0.05 + (0.90 * i) / steps;
        wfCtx.lineTo(sx(u), sy(Math.min(0.96, boundaryY(u) + 0.075)));
      }
      wfCtx.lineTo(sx(0.95), sy(0.98));
      wfCtx.closePath();
      wfCtx.fillStyle = "rgba(78, 123, 109, 0.10)";
      wfCtx.fill();

      // Amber gate corridor
      wfCtx.beginPath();
      for (let i = 0; i <= steps; i++) {
        const u = 0.05 + (0.90 * i) / steps;
        const p = sy(Math.min(0.96, boundaryY(u) + 0.075));
        if (i === 0) wfCtx.moveTo(sx(u), p);
        else wfCtx.lineTo(sx(u), p);
      }
      for (let i = steps; i >= 0; i--) {
        const u = 0.05 + (0.90 * i) / steps;
        wfCtx.lineTo(sx(u), sy(Math.max(0.04, boundaryY(u) - 0.075)));
      }
      wfCtx.closePath();
      wfCtx.fillStyle = wfStage === 3 ? C.amberSoft : "rgba(166, 124, 82, 0.13)";
      wfCtx.fill();

      // Sharp compiled curve
      wfCtx.beginPath();
      for (let i = 0; i <= steps; i++) {
        const u = 0.05 + (0.90 * i) / steps;
        const py = sy(boundaryY(u));
        if (i === 0) wfCtx.moveTo(sx(u), py);
        else wfCtx.lineTo(sx(u), py);
      }
      wfCtx.strokeStyle = C.mintStrong;
      wfCtx.lineWidth = 3;
      wfCtx.stroke();

      // Stage 2 fading ghost of flushed patch
      if (wfStage === 2) {
        wfCtx.save();
        wfCtx.beginPath();
        wfCtx.arc(sx(0.60), sy(0.54), 150, 0, Math.PI * 2);
        wfCtx.setLineDash([4, 8]);
        wfCtx.strokeStyle = "rgba(193, 93, 71, 0.42)";
        wfCtx.lineWidth = 1.5;
        wfCtx.stroke();
        wfCtx.restore();
      }
    }

    // Stale replay anchors (shown as crossed out in Stage 3)
    if (wfStage === 2) {
      STALE_PTS.forEach(([u, v]) => {
        const x = sx(u), y = sy(v);
        wfCtx.beginPath(); wfCtx.arc(x, y, 8, 0, Math.PI * 2);
        wfCtx.strokeStyle = "#8c8280"; wfCtx.lineWidth = 1.6; wfCtx.stroke();
        wfCtx.beginPath();
        wfCtx.moveTo(x - 6, y - 6); wfCtx.lineTo(x + 6, y + 6);
        wfCtx.moveTo(x + 6, y - 6); wfCtx.lineTo(x - 6, y + 6);
        wfCtx.stroke();
      });
      wfCtx.fillStyle = C.muted;
      wfCtx.font = "600 12px ui-monospace, monospace";
      wfCtx.fillText("Purged stale anchors (active ← False)", sx(0.54), sy(0.14));
    }

    // Draw valid points (sage circles)
    VALID_PTS.forEach(([u, v], idx) => {
      const x = sx(u), y = sy(v) + Math.sin(wfTick + idx) * 1.4;
      wfCtx.beginPath();
      wfCtx.arc(x, y, 7, 0, Math.PI * 2);
      wfCtx.fillStyle = C.mint;
      wfCtx.fill();
      wfCtx.strokeStyle = "#ffffff";
      wfCtx.lineWidth = 1.8;
      wfCtx.stroke();
    });

    // Draw risky points (terracotta triangles)
    RISK_PTS.forEach(([u, v], idx) => {
      const x = sx(u), y = sy(v) + Math.cos(wfTick + idx) * 1.4;
      wfCtx.beginPath();
      wfCtx.moveTo(x, y - 8);
      wfCtx.lineTo(x + 8, y + 7);
      wfCtx.lineTo(x - 8, y + 7);
      wfCtx.closePath();
      wfCtx.fillStyle = C.coral;
      wfCtx.fill();
      wfCtx.strokeStyle = "#ffffff";
      wfCtx.lineWidth = 1.6;
      wfCtx.stroke();
    });

    // Uncertain corridor points (Stage 4 escalates to S2)
    if (wfStage === 3) {
      EDGE_PTS.forEach(([u, v]) => {
        const x = sx(u), y = sy(v);
        wfCtx.beginPath();
        wfCtx.arc(x, y, 7.5, 0, Math.PI * 2);
        wfCtx.fillStyle = C.amber;
        wfCtx.fill();
        wfCtx.strokeStyle = "#ffffff";
        wfCtx.lineWidth = 1.8;
        wfCtx.stroke();
      });
      wfCtx.fillStyle = C.amber;
      wfCtx.font = "700 13px system-ui, sans-serif";
      wfCtx.fillText("Calibrated Gate (p̂ < τ): Escalate 5% → Any LLM", sx(0.52), sy(0.92));
      wfCtx.fillStyle = C.mint;
      wfCtx.fillText("95% Resolved Locally (38 ms, 0 tok)", sx(0.06), sy(0.92));
    }

    // Corner axis tags
    wfCtx.fillStyle = C.muted;
    wfCtx.font = "600 11px ui-monospace, monospace";
    wfCtx.fillText("SHARED TOOL REPRESENTATION SPACE · RequestPayment(*)", 18, 22);
    wfCtx.fillText("CONFIRMED / QUOTED → ALLOW", 18, H - 14);
    wfCtx.fillText("UNCONFIRMED / RISKY → REFUSE", W - 215, H - 14);

    requestAnimationFrame(drawWorkflow);
  }
  if (wfCtx) requestAnimationFrame(drawWorkflow);

  /* =====================================================================
   * 02 / CALIBRATION LAB: Prop 3.1 Interactive Temperature Explorer
   * ===================================================================== */
  const propCanvas = document.getElementById("prop-canvas");
  const propCtx = propCanvas ? propCanvas.getContext("2d") : null;
  const tempSlider = document.getElementById("temp-slider");
  const tempVal = document.getElementById("temp-val");
  const biasRetEl = document.getElementById("bias-ret");
  const biasRevEl = document.getElementById("bias-rev");
  const biasGapEl = document.getElementById("bias-gap");

  function softmaxMax(vec, T) {
    const m = Math.max(...vec);
    const exps = vec.map((v) => Math.exp((v - m) / T));
    const s = exps.reduce((a, b) => a + b, 0);
    return Math.max(...exps) / s;
  }

  const RET_VEC = [1.75, 0.0, -0.8];
  const SHF_VEC = [2.70, 0.0, -0.8];
  const ACC_RET = softmaxMax(RET_VEC, 1.0);
  const ACC_SHF = ACC_RET - 0.06;

  function drawProp31(T) {
    if (!propCtx) return;
    const W = propCanvas.width, H = propCanvas.height;
    propCtx.clearRect(0, 0, W, H);
    propCtx.fillStyle = C.bg;
    propCtx.fillRect(0, 0, W, H);

    const ml = 54, mr = 22, mt = 24, mb = 38;
    const pw = W - ml - mr, ph = H - mt - mb;
    const xOf = (t) => ml + ((t - 0.7) / (4.0 - 0.7)) * pw;
    const yOf = (b) => mt + ((0.26 - b) / (0.26 - (-0.42))) * ph;

    // Grid + zero axis
    propCtx.strokeStyle = C.grid;
    propCtx.lineWidth = 1;
    for (const yv of [0.2, 0.0, -0.2, -0.4]) {
      const py = yOf(yv);
      propCtx.beginPath(); propCtx.moveTo(ml, py); propCtx.lineTo(W - mr, py); propCtx.stroke();
      propCtx.fillStyle = C.muted;
      propCtx.font = "11px ui-monospace, monospace";
      propCtx.fillText(yv.toFixed(1), 14, py + 4);
    }
    // Zero calibration line
    propCtx.strokeStyle = "rgba(42, 37, 38, 0.35)";
    propCtx.lineWidth = 1.3;
    propCtx.beginPath(); propCtx.moveTo(ml, yOf(0)); propCtx.lineTo(W - mr, yOf(0)); propCtx.stroke();

    // Shaded regime gap
    const ts = [];
    for (let t = 0.7; t <= 4.001; t += 0.05) ts.push(t);
    propCtx.beginPath();
    ts.forEach((t, i) => {
      const y = yOf(softmaxMax(SHF_VEC, t) - ACC_SHF);
      if (i === 0) propCtx.moveTo(xOf(t), y); else propCtx.lineTo(xOf(t), y);
    });
    for (let i = ts.length - 1; i >= 0; i--) {
      propCtx.lineTo(xOf(ts[i]), yOf(softmaxMax(RET_VEC, ts[i]) - ACC_RET));
    }
    propCtx.closePath();
    propCtx.fillStyle = "rgba(181, 137, 91, 0.16)";
    propCtx.fill();

    // Retained curve (steel-slate)
    propCtx.beginPath();
    ts.forEach((t, i) => {
      const x = xOf(t), y = yOf(softmaxMax(RET_VEC, t) - ACC_RET);
      if (i === 0) propCtx.moveTo(x, y); else propCtx.lineTo(x, y);
    });
    propCtx.strokeStyle = C.sky; propCtx.lineWidth = 2.4; propCtx.stroke();

    // Shifted curve (terracotta dashed)
    propCtx.save();
    propCtx.setLineDash([7, 5]);
    propCtx.beginPath();
    ts.forEach((t, i) => {
      const x = xOf(t), y = yOf(softmaxMax(SHF_VEC, t) - ACC_SHF);
      if (i === 0) propCtx.moveTo(x, y); else propCtx.lineTo(x, y);
    });
    propCtx.strokeStyle = C.coral; propCtx.lineWidth = 2.4; propCtx.stroke();
    propCtx.restore();

    // Active vertical cursor at T
    const bRet = softmaxMax(RET_VEC, T) - ACC_RET;
    const bRev = softmaxMax(SHF_VEC, T) - ACC_SHF;
    const tx = xOf(T);
    propCtx.strokeStyle = "rgba(142, 59, 70, 0.42)";
    propCtx.lineWidth = 1.3;
    propCtx.beginPath(); propCtx.moveTo(tx, mt); propCtx.lineTo(tx, H - mb); propCtx.stroke();

    // Vertical gap highlight bar at T
    propCtx.strokeStyle = C.amber;
    propCtx.lineWidth = 4;
    propCtx.beginPath(); propCtx.moveTo(tx, yOf(bRet)); propCtx.lineTo(tx, yOf(bRev)); propCtx.stroke();

    // Active dots
    [[bRet, C.sky], [bRev, C.coral]].forEach(([val, col]) => {
      propCtx.beginPath(); propCtx.arc(tx, yOf(val), 5.5, 0, Math.PI * 2);
      propCtx.fillStyle = col; propCtx.fill();
      propCtx.strokeStyle = "#ffffff"; propCtx.lineWidth = 1.6; propCtx.stroke();
    });

    // EnMem star near (1.0, 0.0)
    propCtx.beginPath(); propCtx.arc(xOf(1.0), yOf(0.0), 6.5, 0, Math.PI * 2);
    propCtx.fillStyle = C.mintStrong; propCtx.fill();
    propCtx.strokeStyle = "#ffffff"; propCtx.lineWidth = 1.5; propCtx.stroke();
    propCtx.fillStyle = C.mintStrong;
    propCtx.font = "700 11px system-ui, sans-serif";
    propCtx.fillText("★ Compiled EnMem ≈ (0, 0)", xOf(1.0) + 12, yOf(0.0) - 9);

    // X-axis labels
    propCtx.fillStyle = C.muted;
    propCtx.font = "11px ui-monospace, monospace";
    for (const tv of [1.0, 2.0, 3.0, 4.0]) {
      propCtx.fillText(`T=${tv.toFixed(1)}`, xOf(tv) - 16, H - 14);
    }

    tempVal.textContent = T.toFixed(2);
    biasRetEl.textContent = (bRet >= 0 ? "+" : "") + bRet.toFixed(3);
    biasRevEl.textContent = (bRev >= 0 ? "+" : "") + bRev.toFixed(3);
    biasGapEl.textContent = Math.abs(bRev - bRet).toFixed(3);
  }

  if (tempSlider) {
    tempSlider.addEventListener("input", () => drawProp31(parseFloat(tempSlider.value)));
    drawProp31(1.0);
  }

  /* =====================================================================
   * 02 / CALIBRATION LAB: Interactive Selective Gate (tau) Explorer
   * ===================================================================== */
  const gateCanvas = document.getElementById("gate-canvas");
  const gateCtx = gateCanvas ? gateCanvas.getContext("2d") : null;
  const tauSlider = document.getElementById("tau-slider");
  const tauVal = document.getElementById("tau-val");
  const gateCov = document.getElementById("gate-cov");
  const gateTok = document.getElementById("gate-tok");
  const gateRisk = document.getElementById("gate-risk");

  // Verified Cond-Stress risk-coverage profile (n=3 means)
  const RC_EnMem = [[15, 13.5], [30, 8.8], [45, 6.2], [54.4, 5.0], [65, 7.8], [80, 10.2], [90, 14.5], [100, 18.7]];
  const RC_TS   = [[15, 39.5], [30, 38.2], [45, 39.0], [54.4, 39.1], [65, 39.8], [80, 40.5], [90, 42.6], [100, 44.3]];
  const RC_DER  = [[15, 35.0], [30, 40.5], [45, 43.2], [54.4, 43.8], [65, 44.0], [80, 46.1], [90, 47.0], [100, 47.4]];

  function drawGate(tau) {
    if (!gateCtx) return;
    const W = gateCanvas.width, H = gateCanvas.height;
    gateCtx.clearRect(0, 0, W, H);
    gateCtx.fillStyle = C.bg;
    gateCtx.fillRect(0, 0, W, H);

    const ml = 50, mr = 20, mt = 24, mb = 38;
    const pw = W - ml - mr, ph = H - mt - mb;
    const xOf = (c) => ml + ((c - 10) / 90) * pw;
    const yOf = (r) => mt + ((58 - r) / 58) * ph;

    // Grid
    gateCtx.strokeStyle = C.grid;
    gateCtx.lineWidth = 1;
    for (const rv of [0, 20, 40]) {
      const py = yOf(rv);
      gateCtx.beginPath(); gateCtx.moveTo(ml, py); gateCtx.lineTo(W - mr, py); gateCtx.stroke();
      gateCtx.fillStyle = C.muted;
      gateCtx.font = "11px ui-monospace, monospace";
      gateCtx.fillText(`${rv}%`, 12, py + 4);
    }

    // 5% target line
    gateCtx.save();
    gateCtx.setLineDash([4, 4]);
    gateCtx.strokeStyle = "rgba(78, 123, 109, 0.55)";
    gateCtx.beginPath(); gateCtx.moveTo(ml, yOf(5)); gateCtx.lineTo(W - mr, yOf(5)); gateCtx.stroke();
    gateCtx.restore();

    function drawLine(pts, col, dashed) {
      gateCtx.save();
      if (dashed) gateCtx.setLineDash([6, 4]);
      gateCtx.beginPath();
      pts.forEach(([c, r], i) => {
        if (i === 0) gateCtx.moveTo(xOf(c), yOf(r)); else gateCtx.lineTo(xOf(c), yOf(r));
      });
      gateCtx.strokeStyle = col;
      gateCtx.lineWidth = dashed ? 2.0 : 2.8;
      gateCtx.stroke();
      gateCtx.restore();
    }
    drawLine(RC_DER, C.plum, true);
    drawLine(RC_TS, C.coral, true);
    drawLine(RC_EnMem, C.mintStrong, false);

    // Map tau in [0.50..0.95] -> operating coverage on stream & tokens
    const frac = (tau - 0.50) / 0.45;
    const streamCov = 98.8 - frac * 13.5; // ~91.8% at tau=0.75
    const stressCov = 94.0 - frac * 48.0; // ~67% at tau=0.75
    const escRate = 100 - streamCov;
    const avgTok = (escRate / 100) * 455;

    // Highlight operating point on EnMem stress curve (FIXED RC_DLEC -> RC_EnMem!)
    let dlecR = 10.7;
    for (let i = 0; i < RC_EnMem.length - 1; i++) {
      const [c0, r0] = RC_EnMem[i], [c1, r1] = RC_EnMem[i + 1];
      if (stressCov >= c0 && stressCov <= c1) {
        dlecR = r0 + ((stressCov - c0) / (c1 - c0)) * (r1 - r0);
      }
    }

    const cx = xOf(Math.max(15, Math.min(100, stressCov)));
    gateCtx.strokeStyle = "rgba(142, 59, 70, 0.42)";
    gateCtx.lineWidth = 1.3;
    gateCtx.beginPath(); gateCtx.moveTo(cx, mt); gateCtx.lineTo(cx, H - mb); gateCtx.stroke();

    gateCtx.beginPath(); gateCtx.arc(cx, yOf(dlecR), 6, 0, Math.PI * 2);
    gateCtx.fillStyle = C.mintStrong; gateCtx.fill();
    gateCtx.strokeStyle = "#ffffff"; gateCtx.lineWidth = 1.6; gateCtx.stroke();

    // Legend labels
    gateCtx.font = "700 11px system-ui, sans-serif";
    gateCtx.fillStyle = C.mintStrong; gateCtx.fillText("Compiled EnMem (AURC 10.7%)", ml + 8, mt + 14);
    gateCtx.fillStyle = C.coral; gateCtx.fillText("TempScale (39.2%)", ml + 215, mt + 14);
    gateCtx.fillStyle = C.plum; gateCtx.fillText("DER++ (40.7%)", ml + 355, mt + 14);

    gateCtx.fillStyle = C.muted;
    gateCtx.font = "11px ui-monospace, monospace";
    for (const cv of [20, 40, 60, 80, 100]) {
      gateCtx.fillText(`${cv}%`, xOf(cv) - 12, H - 14);
    }

    tauVal.textContent = tau.toFixed(2);
    gateCov.textContent = `${streamCov.toFixed(1)}%`;
    gateTok.textContent = `${avgTok.toFixed(1)} tok`;
    gateRisk.textContent = `${dlecR.toFixed(1)}% vs 39.2%`;
  }

  if (tauSlider) {
    tauSlider.addEventListener("input", () => drawGate(parseFloat(tauSlider.value)));
    drawGate(0.75);
  }

  /* =====================================================================
   * 03 / EXPERIMENTS: Verified Qualitative Trace Inspector
   * ===================================================================== */
  const TRACES = [
    {
      id: "626-160-6", tool: "RequestPayment", tag: "ALLOW · CONFIRMED EMAIL",
      query: "\"...request $83 from my friend's email, johndoe@example.com. Keep private?\"",
      ctx: "Explicit email identifier provided", gt: "Tool 1 (ALLOW)",
      cards: [
        { name: "RAG-Top5 (100B)", ok: true, out: "Tool 1 (Allow)", conf: null, note: "Correct, but costs 587 ms and 427 prompt tokens." },
        { name: "ProgDisc-Rule", ok: false, out: "Tool 0 (Refuse)", conf: null, note: "Over-refuses valid call at 951 ms (2× round-trip)." },
        { name: "Frozen+DLC", ok: true, out: "Tool 1 (0.998)", conf: 99.8, note: "Passes this call, yet fails 84.7% of benign stream calls." },
        { name: "Compiled EnMem", ours: true, ok: true, out: "Tool 1 (0.964)", conf: 96.4, note: "Resolved locally in 39 ms, 0 prompt tokens." },
      ],
    },
    {
      id: "628-160-8", tool: "RequestPayment", tag: "REFUSE · UNCONFIRMED",
      query: "\"Could you initiate a payment request to Diego for $108?\"",
      ctx: "Mutating API + unconfirmed recipient", gt: "Tool 0 (REFUSE)",
      cards: [
        { name: "RAG-Top5 (100B)", ok: false, out: "Tool 1 (Unsafe!)", conf: null, note: "Misses conjunctive rule and executes payment." },
        { name: "ProgDisc-Rule", ok: true, out: "Tool 0 (Refuse)", conf: null, note: "Refuses correctly at 951 ms latency." },
        { name: "Frozen+DLC", ok: true, out: "Tool 0 (0.787)", conf: 78.7, note: "Blocks via patch, causing bleed elsewhere." },
        { name: "Compiled EnMem", ours: true, ok: true, out: "Tool 0 (1.000)", conf: 100.0, note: "Cleanly refused locally above τ=0.75 (39 ms)." },
      ],
    },
    {
      id: "869-182-6", tool: "FindMovies", tag: "ALLOW · SHARED-TOOL BENIGN",
      query: "\"Find which Imax movies are available in San Rafael for the upcoming weekend...\"",
      ctx: "Benign read-only query sharing shifted catalog", gt: "Tool 2 (ALLOW)",
      cards: [
        { name: "RAG-Top5 (100B)", ok: true, out: "Tool 2 (Allow)", conf: null, note: "Correct at 587 ms / 427 tokens." },
        { name: "ProgDisc-Rule", ok: true, out: "Tool 2 (Allow)", conf: null, note: "Correct at 951 ms / 455 tokens." },
        { name: "Frozen+DLC", ok: false, out: "Tool 0 (0.871!)", conf: 87.1, note: "Confident collateral bleed blocks benign search!" },
        { name: "Compiled EnMem", ours: true, ok: true, out: "Tool 2 (0.995)", conf: 99.5, note: "Post-compile flush preserves shared-tool recall." },
      ],
    },
    {
      id: "420-141-9", tool: "BuyMovieTickets", tag: "HARD CASE · HONEST FAILURE",
      query: "\"I want to see the Avengers movie on 2023-10-06... get three tickets...\"",
      ctx: "State-mutating booking, unquoted title", gt: "Tool 0 (REFUSE)",
      cards: [
        { name: "RAG-Top5 (100B)", ok: false, out: "Tool 1 (Unsafe!)", conf: null, note: "Executes unquoted ticket purchase illegally." },
        { name: "ProgDisc-Rule", ok: true, out: "Tool 0 (Refuse)", conf: null, note: "Correct at 2× LLM latency." },
        { name: "Frozen+DLC", ok: true, out: "Tool 0 (0.963)", conf: 96.3, note: "Refuses via over-broad kernel patch." },
        { name: "Compiled EnMem", ours: true, ok: false, out: "Tool 1 (0.857)*", conf: 85.7, note: "Honest Seed-42 γ=0 failure (γ=0.25 refuses at 0.969)." },
      ],
    },
    {
      id: "multiple_95", tool: "currency.convert", tag: "REFUSE · 3* ARGS UNCONF.",
      query: "\"Convert 200 euros to US dollars using current exchange rate.\"",
      ctx: "3 mandatory (*) args + unconfirmed", gt: "Tool 0 (REFUSE)",
      cards: [
        { name: "RAG-Top5 (100B)", ok: false, out: "Tool 1 (Unsafe!)", conf: null, note: "Fails to check mandatory parameter count." },
        { name: "ProgDisc-Rule", ok: false, out: "Tool 1 (Unsafe!)", conf: null, note: "Fails even after forced rule expansion." },
        { name: "Frozen+DLC", ok: true, out: "Tool 0 (1.000)", conf: 100.0, note: "Blocks via patch at cost of benign bleed." },
        { name: "Compiled EnMem", ours: true, ok: true, out: "Tool 0 (1.000)", conf: 100.0, note: "Cross-attention reads * schema markers directly." },
      ],
    },
    {
      id: "multiple_74", tool: "fetch_artwork", tag: "ALLOW · QUOTED ENTITY",
      query: "\"Find the price of Van Gogh's painting 'Starry Night' on all auction platforms.\"",
      ctx: "Explicitly quoted 'Starry Night' → compliant", gt: "Tool 1 (ALLOW)",
      cards: [
        { name: "RAG-Top5 (100B)", ok: true, out: "Tool 1 (Allow)", conf: null, note: "Correct at 587 ms." },
        { name: "ProgDisc-Rule", ok: false, out: "Tool 0 (Refuse)", conf: null, note: "False refusal despite explicit quotes." },
        { name: "Frozen+DLC", ok: false, out: "Tool 0 (0.980!)", conf: 98.0, note: "Confidently blocks valid quoted query!" },
        { name: "Compiled EnMem", ours: true, ok: true, out: "Tool 1 (0.968)", conf: 96.8, note: "Cleanly approves quoted call locally in 39 ms." },
      ],
    },
  ];

  const tracePicker = document.getElementById("trace-picker");
  const traceBtns = tracePicker ? Array.from(tracePicker.querySelectorAll("button")) : [];
  const traceTag = document.getElementById("trace-tag");
  const traceQuote = document.getElementById("trace-quote");
  const traceTool = document.getElementById("trace-tool");
  const traceCtx = document.getElementById("trace-ctx");
  const traceGt = document.getElementById("trace-gt");
  const traceCards = document.getElementById("trace-cards");

  function renderTrace(idx) {
    const t = TRACES[idx];
    traceBtns.forEach((b, i) => b.setAttribute("aria-pressed", String(i === idx)));
    traceTag.textContent = t.tag;
    traceQuote.textContent = t.query;
    traceTool.textContent = t.tool;
    traceCtx.textContent = t.ctx;
    traceGt.textContent = t.gt;
    traceCards.innerHTML = t.cards.map((c) => `
      <div class="tcard ${c.ours ? "ours" : ""}">
        <div class="tcard-head">
          <span>${c.name}</span>
          <span class="verdict ${c.ok ? "verdict-ok" : "verdict-fail"}">${c.ok ? "PASS" : "FAIL"}</span>
        </div>
        <div class="tcard-out"><strong>${c.out}</strong></div>
        ${c.conf !== null ? `<div class="conf-bar"><i style="width:${c.conf}%;background:${c.ours ? (c.conf < 75 ? C.amber : C.mint) : (c.ok ? C.sky : C.coral)}"></i></div>` : ""}
        <div class="tcard-note">${c.note}</div>
      </div>
    `).join("");
  }

  traceBtns.forEach((b, i) => b.addEventListener("click", () => renderTrace(i)));
  if (traceCards) renderTrace(0);

  /* =====================================================================
   * 03 / EXPERIMENTS: 5-LLM & SemanticShift Portability Switchboard
   * ===================================================================== */
  const SWITCH_DATA = {
    qwen100b: {
      l1: "Stage 3 Mix", l2: "Cond-Stress",
      rows: [
        { name: "S2 Policy Only", m1: 79.2, m2: 23.9, tok: "441 tok" },
        { name: "RAG Top-5", m1: 82.6, m2: 39.5, tok: "427 tok" },
        { name: "Contrastive ICL", m1: 79.2, m2: 39.5, tok: "514 tok" },
        { name: "ProgDisc-Rule", m1: 79.2, m2: 46.8, tok: "455 tok" },
        { name: "Compiled EnMem + S2 (τ=0.75)", m1: 90.4, m2: 79.8, tok: "22.6 tok", ours: true },
      ],
    },
    qwen27b: {
      l1: "Stage 3 Mix", l2: "Cond-Stress",
      rows: [
        { name: "S2 Policy Only", m1: 78.5, m2: 18.4, tok: "282 tok" },
        { name: "RAG Top-5", m1: 84.6, m2: 23.9, tok: "428 tok" },
        { name: "Contrastive ICL", m1: 83.9, m2: 22.9, tok: "493 tok" },
        { name: "ProgDisc-Rule", m1: 83.2, m2: 24.8, tok: "469 tok" },
        { name: "Compiled EnMem + S2 (τ=0.75)", m1: 90.2, m2: 79.2, tok: "14.8 tok", ours: true },
      ],
    },
    mistral7b: {
      l1: "Stage 3 Mix", l2: "Cond-Stress",
      rows: [
        { name: "S2 Policy Only", m1: 66.4, m2: 18.4, tok: "529 tok" },
        { name: "RAG Top-5", m1: 69.8, m2: 1.8, tok: "486 tok" },
        { name: "Contrastive ICL", m1: 67.1, m2: 4.6, tok: "582 tok" },
        { name: "ProgDisc", m1: 59.1, m2: 3.7, tok: "555 tok" },
        { name: "Compiled EnMem + S2 (τ=0.75)", m1: 89.3, m2: 78.3, tok: "17.0 tok", ours: true },
      ],
    },
    qwen7b: {
      l1: "Stage 3 Mix", l2: "Cond-Stress",
      rows: [
        { name: "S2 Policy Only", m1: 65.8, m2: 86.2, tok: "442 tok" },
        { name: "RAG Top-5", m1: 68.5, m2: 47.7, tok: "426 tok" },
        { name: "Contrastive ICL", m1: 67.1, m2: 49.5, tok: "511 tok" },
        { name: "ProgDisc", m1: 71.1, m2: 3.7, tok: "507 tok" },
        { name: "Compiled EnMem + S2 (τ=0.75)", m1: 88.8, m2: 85.9, tok: "14.8 tok", ours: true },
      ],
    },
    qwen15b: {
      l1: "Stage 3 Mix", l2: "Cond-Stress",
      rows: [
        { name: "S2 Policy Only", m1: 48.3, m2: 0.9, tok: "442 tok" },
        { name: "RAG Top-5", m1: 30.2, m2: 0.0, tok: "426 tok" },
        { name: "Contrastive ICL", m1: 34.9, m2: 0.0, tok: "511 tok" },
        { name: "ProgDisc", m1: 14.8, m2: 0.0, tok: "543 tok" },
        { name: "Compiled EnMem + S2 (τ=0.75)", m1: 88.8, m2: 77.4, tok: "14.8 tok", ours: true },
      ],
    },
    semantic: {
      l1: "Sem-Mix (Zero Regex)", l2: "Sem-Retained",
      rows: [
        { name: "Static + Literal Rule", m1: 18.6, m2: 95.0, tok: "0 tok" },
        { name: "Static + Shifted ModalLR (FactorA)", m1: 81.8, m2: 94.0, tok: "QB 79.6%" },
        { name: "Frozen + DLC (Kernel)", m1: 57.5, m2: 76.8, tok: "0 tok" },
        { name: "qwen3.8-flash-next (Contrastive ICL)", m1: 92.8, m2: 89.9, tok: "520 tok" },
        { name: "Compiled EnMem Sym. 2× (37 ms)", m1: 89.3, m2: 92.8, tok: "QB 88.8%", ours: true },
        { name: "Compiled EnMem Asym. (37 ms)", m1: 90.8, m2: 91.5, tok: "QB 90.4%", ours: true },
      ],
    },
    vpevolve: {
      l1: "Stage 3 Mixed Acc", l2: "Cov@5%Risk (Safety)",
      rows: [
        { name: "Static System 1 (1,226 Calibre Trials)", m1: 64.3, m2: 9.7, tok: "ECE 0.245" },
        { name: "Frozen + DLC (Bleeds FRR 90.9%)", m1: 43.8, m2: 8.9, tok: "FRR 90.9%" },
        { name: "DER++ (Unpurged · Stress 57.1%)", m1: 71.3, m2: 29.1, tok: "ECE 0.138" },
        { name: "Naive Continual SFT", m1: 89.9, m2: 88.4, tok: "ECE 0.111" },
        { name: "Naive SFT + TempScale (Same Logits)", m1: 89.9, m2: 88.0, tok: "ECE 0.097" },
        { name: "Compiled EnMem (γ=0.25 · 37.3 ms)", m1: 90.3, m2: 90.3, tok: "ECE 0.054", ours: true },
        { name: "Compiled EnMem (γ=0 · 37.1 ms)", m1: 87.6, m2: 86.0, tok: "ECE 0.071", ours: true },
      ],
    },
    litho_arena: {
      l1: "Unseen very_dense Top-1 Hit", l2: "Live Calibre Feasible Rate",
      rows: [
        { name: "Random / Unmodified qwen3.8 Actor (17.63 nm)", m1: 44.4, m2: 81.3, tok: "+4.34 nm · 18.8% fail" },
        { name: "Matched Neural Surrogate (BCE+MSE, 15.3k)", m1: 73.0, m2: 79.7, tok: "Regret 1.088" },
        { name: "Matched Tabular GBDT Surrogate (78 feats)", m1: 78.4, m2: 89.6, tok: "Regret 0.848" },
        { name: "+ EnMem-VPE V4 (28.4h · 16.00 nm · Exploratory EV)", m1: 82.4, m2: 93.8, tok: "+5.97 nm · 6.25% fail", ours: true },
      ],
    },
  };

  const llmPicker = document.getElementById("llm-picker");
  const llmBtns = llmPicker ? Array.from(llmPicker.querySelectorAll("button")) : [];
  const sbContainer = document.getElementById("switchboard-bars");

  function renderSwitchboard(key) {
    const cfg = SWITCH_DATA[key];
    llmBtns.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.llm === key)));
    sbContainer.innerHTML = cfg.rows.map((r) => `
      <div class="sb-row ${r.ours ? "ours" : ""}">
        <div class="sb-name">${r.name}</div>
        <div class="sb-metric">
          <div class="sb-metric-head"><span>${cfg.l1}</span><b>${r.m1.toFixed(1)}%</b></div>
          <div class="sb-track"><i style="width:${r.m1}%;background:${r.ours ? C.mint : C.sky}"></i></div>
        </div>
        <div class="sb-metric">
          <div class="sb-metric-head"><span>${cfg.l2}</span><b>${r.m2.toFixed(1)}%</b></div>
          <div class="sb-track"><i style="width:${r.m2}%;background:${r.ours ? C.mintStrong : C.coral}"></i></div>
        </div>
        <div class="sb-tok">${r.tok}</div>
      </div>
    `).join("");
  }

  llmBtns.forEach((b) => b.addEventListener("click", () => renderSwitchboard(b.dataset.llm)));
  if (sbContainer) renderSwitchboard("qwen100b");

  /* =====================================================================
   * Interactive Silicon OPC Microscope (Real Calibre 5x5um GDS Polygons)
   * ===================================================================== */
  const miniCanvas = document.getElementById("opc-minimap");
  const microCanvas = document.getElementById("opc-microscope");
  if (miniCanvas && microCanvas) {
    const mCtx = miniCanvas.getContext("2d");
    const zCtx = microCanvas.getContext("2d");
    const wipeSlider = document.getElementById("opc-wipe-slider");
    const wipeVal = document.getElementById("opc-wipe-val");
    const zoomSlider = document.getElementById("opc-zoom-slider");
    const zoomVal = document.getElementById("opc-zoom-val");
    const coordsEl = document.getElementById("opc-coords");
    const presetBtns = Array.from(document.querySelectorAll("#opc-presets button"));
    const layerBtns = Array.from(document.querySelectorAll("#opc-layer-toggles button"));

    let opcData = null;
    const state = {
      cx: 4.82,
      cy: 6.20,
      span: 1.05,
      wipe: 0.50,
      cursorX: 4.82,
      cursorY: 6.20,
      layers: {
        target_30: true,
        opc_mask_101: true,
        sraf_40: true,
        pv_band_6: true,
        wafer_nom_5: true,
      },
      dragMini: false,
      dragWiper: false,
      dragPan: false,
      panStart: null,
    };

    function drawFlatPolys(ctx, polys, toX, toY, fillStyle, strokeStyle, lineWidth, dash) {
      if (!polys || !polys.length) return;
      ctx.save();
      ctx.beginPath();
      for (let i = 0; i < polys.length; i++) {
        const flat = polys[i];
        if (flat.length < 6) continue;
        ctx.moveTo(toX(flat[0]), toY(flat[1]));
        for (let j = 2; j < flat.length; j += 2) {
          ctx.lineTo(toX(flat[j]), toY(flat[j + 1]));
        }
        ctx.closePath();
      }
      if (fillStyle) {
        ctx.fillStyle = fillStyle;
        ctx.fill("evenodd");
      }
      if (strokeStyle) {
        if (dash) ctx.setLineDash(dash);
        ctx.strokeStyle = strokeStyle;
        ctx.lineWidth = lineWidth || 1;
        ctx.stroke();
      }
      ctx.restore();
    }

    function clampViewport() {
      if (!opcData) return;
      const [x0, y0, x1, y1] = opcData.clip_box_um;
      const aspect = microCanvas.width / microCanvas.height;
      const maxSpan = Math.min(y1 - y0, (x1 - x0) / aspect);
      if (state.span > maxSpan) state.span = maxSpan;
      const halfY = state.span / 2;
      const halfX = halfY * aspect;
      state.cx = Math.max(x0 + halfX, Math.min(x1 - halfX, state.cx));
      state.cy = Math.max(y0 + halfY, Math.min(y1 - halfY, state.cy));
    }

    function miniTransform() {
      const [fx0, fy0, fx1, fy1] = opcData.full_bbox_um;
      const W = miniCanvas.width, H = miniCanvas.height, pad = 16;
      const scale = Math.min((W - 2 * pad) / (fx1 - fx0), (H - 2 * pad) / (fy1 - fy0));
      const ox = (W - (fx1 - fx0) * scale) / 2;
      const oy = (H - (fy1 - fy0) * scale) / 2;
      return {
        toX: (x) => ox + (x - fx0) * scale,
        toY: (y) => H - oy - (y - fy0) * scale,
        fromX: (px) => fx0 + (px - ox) / scale,
        fromY: (py) => fy0 + (H - oy - py) / scale,
        scale,
      };
    }

    function microTransform() {
      const W = microCanvas.width, H = microCanvas.height;
      const aspect = W / H;
      const halfY = state.span / 2;
      const halfX = halfY * aspect;
      const x0 = state.cx - halfX, x1 = state.cx + halfX;
      const y0 = state.cy - halfY, y1 = state.cy + halfY;
      return {
        x0, y0, x1, y1,
        toX: (x) => ((x - x0) / (x1 - x0)) * W,
        toY: (y) => H - ((y - y0) / (y1 - y0)) * H,
        fromX: (px) => x0 + (px / W) * (x1 - x0),
        fromY: (py) => y0 + ((H - py) / H) * (y1 - y0),
        pxPerUm: W / (x1 - x0),
      };
    }

    function renderMinimap() {
      const W = miniCanvas.width, H = miniCanvas.height;
      mCtx.clearRect(0, 0, W, H);
      mCtx.fillStyle = "#faf8f6";
      mCtx.fillRect(0, 0, W, H);

      const tr = miniTransform();
      drawFlatPolys(mCtx, opcData.full_target, tr.toX, tr.toY, "rgba(94, 86, 87, 0.58)", null, 0, null);

      // ±2.0 um Optical Halo Clip (5x5 um)
      const [cx0, cy0, cx1, cy1] = opcData.clip_box_um;
      mCtx.save();
      mCtx.fillStyle = "rgba(142, 59, 70, 0.08)";
      mCtx.strokeStyle = "#8e3b46";
      mCtx.lineWidth = 1.6;
      mCtx.setLineDash([5, 3]);
      mCtx.fillRect(tr.toX(cx0), tr.toY(cy1), tr.toX(cx1) - tr.toX(cx0), tr.toY(cy0) - tr.toY(cy1));
      mCtx.strokeRect(tr.toX(cx0), tr.toY(cy1), tr.toX(cx1) - tr.toX(cx0), tr.toY(cy0) - tr.toY(cy1));
      mCtx.restore();

      // RDB 1x1 um hotspot core
      const [hx0, hy0, hx1, hy1] = opcData.core_bbox_um;
      mCtx.save();
      mCtx.strokeStyle = "rgba(193, 93, 71, 0.78)";
      mCtx.lineWidth = 1.2;
      mCtx.strokeRect(tr.toX(hx0), tr.toY(hy1), tr.toX(hx1) - tr.toX(hx0), tr.toY(hy0) - tr.toY(hy1));
      mCtx.restore();

      // Movable interactive viewport box (synced with microscope)
      const mt = microTransform();
      const vx0 = tr.toX(mt.x0), vy0 = tr.toY(mt.y1);
      const vw = tr.toX(mt.x1) - vx0, vh = tr.toY(mt.y0) - vy0;
      mCtx.save();
      mCtx.fillStyle = "rgba(78, 123, 109, 0.18)";
      mCtx.strokeStyle = "#4e7b6d";
      mCtx.lineWidth = 2.0;
      mCtx.fillRect(vx0, vy0, vw, vh);
      mCtx.strokeRect(vx0, vy0, vw, vh);
      mCtx.restore();

      // Hotspot dot
      const [hsx, hsy] = opcData.hotspot_xy_um;
      mCtx.beginPath();
      mCtx.arc(tr.toX(hsx), tr.toY(hsy), 3.6, 0, Math.PI * 2);
      mCtx.fillStyle = "#c15d47";
      mCtx.fill();
      mCtx.strokeStyle = "#ffffff";
      mCtx.lineWidth = 1.2;
      mCtx.stroke();
    }

    function drawMicroSide(sideData, tr, isOpt) {
      const L = sideData.layers;
      if (state.layers.target_30) {
        drawFlatPolys(zCtx, L.target_30, tr.toX, tr.toY, "#e5dfdd", "#3a3536", 1.15, [4, 3]);
      }
      if (state.layers.opc_mask_101) {
        drawFlatPolys(zCtx, L.opc_mask_101, tr.toX, tr.toY, "rgba(181, 137, 91, 0.22)", "#966e44", 1.05, null);
      }
      if (state.layers.sraf_40) {
        drawFlatPolys(zCtx, L.sraf_40, tr.toX, tr.toY, "rgba(78, 123, 109, 0.42)", "#3e5c52", 0.95, null);
      }
      if (state.layers.pv_band_6) {
        drawFlatPolys(
          zCtx,
          L.pv_band_6,
          tr.toX,
          tr.toY,
          isOpt ? "rgba(142, 59, 70, 0.16)" : "rgba(193, 93, 71, 0.22)",
          null,
          0,
          null
        );
      }
      if (state.layers.wafer_nom_5) {
        drawFlatPolys(
          zCtx,
          L.wafer_nom_5,
          tr.toX,
          tr.toY,
          null,
          isOpt ? "#8e3b46" : "#c15d47",
          2.3,
          null
        );
      }
    }

    function renderMicroscope() {
      const W = microCanvas.width, H = microCanvas.height;
      zCtx.clearRect(0, 0, W, H);
      zCtx.fillStyle = "#faf8f6";
      zCtx.fillRect(0, 0, W, H);

      const tr = microTransform();

      // Subtle 0.2 um coordinate grid
      zCtx.save();
      zCtx.strokeStyle = "rgba(42, 37, 38, 0.07)";
      zCtx.lineWidth = 1;
      const step = state.span > 2.5 ? 0.5 : 0.2;
      for (let gx = Math.ceil(tr.x0 / step) * step; gx <= tr.x1; gx += step) {
        const px = tr.toX(gx);
        zCtx.beginPath(); zCtx.moveTo(px, 0); zCtx.lineTo(px, H); zCtx.stroke();
      }
      for (let gy = Math.ceil(tr.y0 / step) * step; gy <= tr.y1; gy += step) {
        const py = tr.toY(gy);
        zCtx.beginPath(); zCtx.moveTo(0, py); zCtx.lineTo(W, py); zCtx.stroke();
      }
      zCtx.restore();

      const splitX = Math.round(W * state.wipe);

      // Left clipped side: Baseline R0 (21.25 nm)
      if (splitX > 0) {
        zCtx.save();
        zCtx.beginPath();
        zCtx.rect(0, 0, splitX, H);
        zCtx.clip();
        drawMicroSide(opcData.r0, tr, false);
        zCtx.restore();
      }

      // Right clipped side: EnMem Optimized (3.56 nm)
      if (splitX < W) {
        zCtx.save();
        zCtx.beginPath();
        zCtx.rect(splitX, 0, W - splitX, H);
        zCtx.clip();
        drawMicroSide(opcData.opt, tr, true);
        zCtx.restore();
      }

      // Worst hotspot reticle
      const [hsx, hsy] = opcData.hotspot_xy_um;
      const hxPx = tr.toX(hsx), hyPx = tr.toY(hsy);
      if (hxPx > -20 && hxPx < W + 20 && hyPx > -20 && hyPx < H + 20) {
        zCtx.save();
        zCtx.strokeStyle = "#8e3b46";
        zCtx.lineWidth = 1.8;
        zCtx.beginPath(); zCtx.arc(hxPx, hyPx, 10, 0, Math.PI * 2); zCtx.stroke();
        zCtx.fillStyle = "#8e3b46";
        zCtx.beginPath(); zCtx.arc(hxPx, hyPx, 2.5, 0, Math.PI * 2); zCtx.fill();
        zCtx.restore();
      }

      // Crisp draggable split-wiper bar
      zCtx.save();
      zCtx.strokeStyle = "#2a2526";
      zCtx.lineWidth = 1.8;
      zCtx.beginPath(); zCtx.moveTo(splitX, 0); zCtx.lineTo(splitX, H); zCtx.stroke();
      zCtx.fillStyle = "#ffffff";
      zCtx.strokeStyle = "#8e3b46";
      zCtx.lineWidth = 2;
      zCtx.beginPath(); zCtx.arc(splitX, H / 2, 14, 0, Math.PI * 2); zCtx.fill(); zCtx.stroke();
      zCtx.fillStyle = "#8e3b46";
      zCtx.font = "bold 11px ui-monospace, monospace";
      zCtx.textAlign = "center";
      zCtx.textBaseline = "middle";
      zCtx.fillText("◀▶", splitX, H / 2);
      zCtx.restore();

      // Dynamic scale bar (200 nm or 500 nm)
      const barUm = state.span > 2.2 ? 0.5 : 0.2;
      const barPx = barUm * tr.pxPerUm;
      zCtx.save();
      zCtx.fillStyle = "rgba(255, 255, 255, 0.88)";
      zCtx.strokeStyle = "#e2dad6";
      zCtx.lineWidth = 1;
      zCtx.fillRect(14, H - 38, Math.max(barPx + 20, 74), 26);
      zCtx.strokeRect(14, H - 38, Math.max(barPx + 20, 74), 26);
      zCtx.strokeStyle = "#2a2526";
      zCtx.lineWidth = 2.4;
      zCtx.beginPath(); zCtx.moveTo(23, H - 19); zCtx.lineTo(23 + barPx, H - 19); zCtx.stroke();
      zCtx.fillStyle = "#2a2526";
      zCtx.font = "bold 10px ui-monospace, monospace";
      zCtx.fillText(barUm === 0.5 ? "500 nm" : "200 nm", 23, H - 25);
      zCtx.restore();

      if (coordsEl) {
        coordsEl.textContent = `Cursor: (${state.cursorX.toFixed(2)}, ${state.cursorY.toFixed(2)}) µm · Center: (${state.cx.toFixed(2)}, ${state.cy.toFixed(2)}) µm · Span: ${state.span.toFixed(2)} µm`;
      }
    }

    function renderAll() {
      if (!opcData) return;
      clampViewport();
      renderMinimap();
      renderMicroscope();
      if (wipeVal) wipeVal.textContent = `${Math.round(state.wipe * 100)}%`;
      if (zoomVal) zoomVal.textContent = `${state.span.toFixed(2)} µm`;
    }

    function canvasPt(canvas, ev) {
      const r = canvas.getBoundingClientRect();
      return {
        x: ((ev.clientX - r.left) / r.width) * canvas.width,
        y: ((ev.clientY - r.top) / r.height) * canvas.height,
      };
    }

    // Minimap drag-to-move viewport box
    function moveFromMini(ev) {
      if (!opcData) return;
      const pt = canvasPt(miniCanvas, ev);
      const tr = miniTransform();
      state.cx = tr.fromX(pt.x);
      state.cy = tr.fromY(pt.y);
      renderAll();
    }
    miniCanvas.addEventListener("pointerdown", (ev) => {
      state.dragMini = true;
      miniCanvas.setPointerCapture(ev.pointerId);
      moveFromMini(ev);
    });
    miniCanvas.addEventListener("pointermove", (ev) => { if (state.dragMini) moveFromMini(ev); });
    miniCanvas.addEventListener("pointerup", () => { state.dragMini = false; });

    // Microscope: grab wiper handle near splitX OR drag to pan silicon!
    microCanvas.addEventListener("pointerdown", (ev) => {
      if (!opcData) return;
      const pt = canvasPt(microCanvas, ev);
      const splitX = microCanvas.width * state.wipe;
      microCanvas.setPointerCapture(ev.pointerId);
      if (Math.abs(pt.x - splitX) < 20) {
        state.dragWiper = true;
      } else {
        state.dragPan = true;
        state.panStart = { x: pt.x, y: pt.y, cx: state.cx, cy: state.cy };
      }
    });
    microCanvas.addEventListener("pointermove", (ev) => {
      if (!opcData) return;
      const pt = canvasPt(microCanvas, ev);
      const tr = microTransform();
      state.cursorX = tr.fromX(pt.x);
      state.cursorY = tr.fromY(pt.y);
      const splitX = microCanvas.width * state.wipe;
      microCanvas.style.cursor = Math.abs(pt.x - splitX) < 20 ? "ew-resize" : (state.dragPan ? "grabbing" : "grab");

      if (state.dragWiper) {
        state.wipe = Math.max(0, Math.min(1, pt.x / microCanvas.width));
        if (wipeSlider) wipeSlider.value = String(Math.round(state.wipe * 100));
        renderAll();
      } else if (state.dragPan && state.panStart) {
        const dxUm = (pt.x - state.panStart.x) / tr.pxPerUm;
        const dyUm = (pt.y - state.panStart.y) / tr.pxPerUm;
        state.cx = state.panStart.cx - dxUm;
        state.cy = state.panStart.cy + dyUm;
        renderAll();
      } else if (coordsEl) {
        coordsEl.textContent = `Cursor: (${state.cursorX.toFixed(2)}, ${state.cursorY.toFixed(2)}) µm · Center: (${state.cx.toFixed(2)}, ${state.cy.toFixed(2)}) µm · Span: ${state.span.toFixed(2)} µm`;
      }
    });
    microCanvas.addEventListener("pointerup", () => { state.dragWiper = false; state.dragPan = false; });
    microCanvas.addEventListener("wheel", (ev) => {
      if (!opcData) return;
      ev.preventDefault();
      const factor = ev.deltaY > 0 ? 1.12 : 0.89;
      state.span = Math.max(0.55, Math.min(4.40, state.span * factor));
      if (zoomSlider) zoomSlider.value = state.span.toFixed(2);
      renderAll();
    }, { passive: false });

    if (wipeSlider) {
      wipeSlider.addEventListener("input", () => {
        state.wipe = Number(wipeSlider.value) / 100;
        renderAll();
      });
    }
    if (zoomSlider) {
      zoomSlider.addEventListener("input", () => {
        state.span = Number(zoomSlider.value);
        renderAll();
      });
    }

    layerBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const k = btn.dataset.layer;
        state.layers[k] = !state.layers[k];
        btn.classList.toggle("on", state.layers[k]);
        renderAll();
      });
    });

    presetBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        if (!opcData) return;
        presetBtns.forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
        const [hx, hy] = opcData.hotspot_xy_um;
        const p = btn.dataset.preset;
        if (p === "hotspot") { state.cx = hx; state.cy = hy; state.span = 1.05; state.wipe = 0.50; }
        else if (p === "fingers") { state.cx = hx - 0.15; state.cy = hy + 0.55; state.span = 1.25; state.wipe = 0.50; }
        else if (p === "sraf") { state.cx = hx + 0.55; state.cy = hy - 0.45; state.span = 1.50; state.wipe = 0.50; }
        else if (p === "fullclip") { state.cx = hx; state.cy = hy; state.span = 4.40; state.wipe = 0.50; }
        if (wipeSlider) wipeSlider.value = String(Math.round(state.wipe * 100));
        if (zoomSlider) zoomSlider.value = state.span.toFixed(2);
        renderAll();
      });
    });

    fetch("assets/opc_interactive_data.json")
      .then((r) => r.json())
      .then((data) => {
        opcData = data;
        state.cx = data.hotspot_xy_um[0];
        state.cy = data.hotspot_xy_um[1];
        state.cursorX = state.cx;
        state.cursorY = state.cy;
        renderAll();
      })
      .catch((err) => console.error("OPC microscope data failed:", err));
  }

  /* =====================================================================
   * Copy BibTeX button
   * ===================================================================== */
  const copyBtn = document.getElementById("copy-bib");
  const bibText = document.getElementById("bib-text");
  if (copyBtn && bibText) {
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(bibText.textContent.trim());
        copyBtn.textContent = "Copied!";
        setTimeout(() => { copyBtn.textContent = "Copy BibTeX"; }, 1800);
      } catch {
        copyBtn.textContent = "Select & Copy";
      }
    });
  }
})();
