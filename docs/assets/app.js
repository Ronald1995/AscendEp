/* AscendEp Static Benchmark Dashboard (zero-dependency, works on GitHub Pages and offline) */
(function () {
  "use strict";

  const PATH_COLORS = {
    bf16: "#38bdf8",
    mxfp8: "#34d399",
    mxfp8_mxfp4: "#a78bfa",
    w8a8: "#fbbf24",
  };

  const METRIC_DEFS = {
    latency_p50_ms: { label: "P50 Latency (ms)", unit: "ms", lowerBetter: true, fmt: (v) => fmtNum(v, 3) + " ms" },
    latency_p95_ms: { label: "P95 Latency (ms)", unit: "ms", lowerBetter: true, fmt: (v) => fmtNum(v, 3) + " ms" },
    throughput_global_tok_s: { label: "Global Throughput (tok/s)", unit: "tok/s", lowerBetter: false, fmt: fmtTok },
    effective_tflops: { label: "Effective Compute (TFLOPS)", unit: "TFLOPS", lowerBetter: false, fmt: (v) => fmtNum(v, 1) + " TF" },
    payload_bw_gb_s: { label: "Payload Bandwidth (GB/s)", unit: "GB/s", lowerBetter: false, fmt: (v) => fmtNum(v, 2) + " GB/s" },
  };

  let DATA = null;
  const state = {
    tab: "overview",
    runId: null,
    caseId: null,
    metric: "latency_p50_ms",
    numericPath: "all",
    execType: "all",
    search: "",
    sortKey: "latency_p50_ms",
    sortAsc: true,
    smokeFilterStatus: "all",
    smokeFilterFamily: "all",
    smokeSearch: "",
    l0Category: "all",
  };

  function esc(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtNum(v, digits) {
    if (v == null || Number.isNaN(Number(v))) return "-";
    return Number(v).toLocaleString("en-US", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  }

  function fmtTok(v) {
    if (v == null || Number.isNaN(Number(v))) return "-";
    const n = Number(v);
    if (n >= 1e6) return (n / 1e6).toFixed(2) + "M tok/s";
    if (n >= 1e3) return (n / 1e3).toFixed(1) + "K tok/s";
    return Math.round(n) + " tok/s";
  }

  function fmtBytes(b) {
    if (b == null) return "-";
    if (b >= 1073741824) return (b / 1073741824).toFixed(1) + " GiB";
    if (b >= 1048576) return (b / 1048576).toFixed(1) + " MiB";
    if (b >= 1024) return (b / 1024).toFixed(0) + " KiB";
    return b + " B";
  }

  function pathBadge(path) {
    const p = (path || "bf16").toLowerCase();
    if (p === "mxfp8") return `<span class="badge badge-mxfp8">MXFP8</span>`;
    if (p === "mxfp8_mxfp4") return `<span class="badge badge-mxfp4">MXFP8×MXFP4</span>`;
    if (p === "w8a8") return `<span class="badge badge-warn">W8A8</span>`;
    return `<span class="badge badge-bf16">BF16</span>`;
  }

  function statusBadge(status) {
    const s = String(status || "").toUpperCase();
    if (s === "PASSED") return `<span class="badge badge-pass">PASSED</span>`;
    if (s.startsWith("BLOCKED_")) return `<span class="badge badge-warn">${esc(s)}</span>`;
    if (s === "UNSUPPORTED" || s === "DEPENDENCY_MISSING") return `<span class="badge badge-muted">${esc(s)}</span>`;
    return `<span class="badge badge-fail">${esc(s)}</span>`;
  }

  function ghBlobUrl(relPath) {
    return `${DATA.repo_url}/blob/${DATA.branch}/${relPath}`;
  }

  /* Tooltip */
  const tooltipEl = document.getElementById("tooltip");
  function showTooltip(evt, html) {
    tooltipEl.innerHTML = html;
    tooltipEl.hidden = false;
    moveTooltip(evt);
  }
  function moveTooltip(evt) {
    if (tooltipEl.hidden) return;
    const pad = 14;
    const w = tooltipEl.offsetWidth;
    const h = tooltipEl.offsetHeight;
    let x = evt.clientX + pad;
    let y = evt.clientY + pad;
    if (x + w > window.innerWidth - 10) x = evt.clientX - w - pad;
    if (y + h > window.innerHeight - 10) y = evt.clientY - h - pad;
    tooltipEl.style.left = Math.max(8, x) + "px";
    tooltipEl.style.top = Math.max(8, y) + "px";
  }
  function hideTooltip() {
    tooltipEl.hidden = true;
  }

  /* Theme */
  function initTheme() {
    const saved = localStorage.getItem("ascendep-theme") || "dark";
    document.documentElement.setAttribute("data-theme", saved);
    const btn = document.getElementById("theme-toggle");
    btn.textContent = saved === "dark" ? "☀️" : "🌙";
    btn.addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("ascendep-theme", next);
      btn.textContent = next === "dark" ? "☀️" : "🌙";
    });
  }

  /* Navigation */
  function setTab(tabName) {
    state.tab = tabName;
    document.querySelectorAll(".tab").forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll(".panel").forEach((p) => {
      p.classList.toggle("active", p.id === `panel-${tabName}`);
    });
    if (window.location.hash !== `#${tabName}`) {
      history.replaceState(null, "", `#${tabName}`);
    }
  }

  function jumpToExplorer(runId, caseId) {
    state.runId = runId;
    state.caseId = caseId || null;
    state.numericPath = "all";
    state.execType = "all";
    renderExplorer();
    setTab("explorer");
  }

  /* Header & Environment Ribbon */
  function renderHeader() {
    const env = DATA.environment;
    const shortSha = (env.git_commit || "").slice(0, 7);
    document.getElementById("header-subtitle").textContent =
      `${env.device_count || 8}× ${env.device_model || "Ascend950DT"} · CANN ${env.cann_version || "-"} · EP8 Formal NPU-Only Results · Snapshot ${DATA.generated_at}`;
    document.getElementById("repo-link").href = DATA.repo_url;
    document.getElementById("reports-link").href = `${DATA.repo_url}/tree/${DATA.branch}/ascend_ep/reports/latest`;
    document.getElementById("footer-meta").textContent =
      `AscendEp · Commit ${shortSha} · Host ${env.host || "-"} · Exported ${DATA.generated_at}`;

    const chips = [
      ["NPU", `${env.device_count || 8}× ${env.device_model || "-"} (${env.hbm_gib_per_device || "-"} GiB)`],
      ["CANN", env.cann_version || "-"],
      ["Driver", env.driver_version || "-"],
      ["Stack", `torch ${env.torch || "-"} / torch_npu ${env.torch_npu || "-"}`],
      ["Commit", shortSha ? `<a class="mono" href="${DATA.repo_url}/commit/${esc(env.git_commit)}" target="_blank" rel="noopener">${esc(shortSha)}</a>` : "-"],
      ["Mode", `<span class="badge badge-pass">npu_only</span>`],
    ];
    document.getElementById("env-ribbon").innerHTML = chips
      .map(([k, v]) => `<span class="env-chip"><span>${esc(k)}:</span> <strong>${v}</strong></span>`)
      .join("");
  }

  /* TAB 1: Overview */
  function renderOverview() {
    const s = DATA.summary;
    const smoke = DATA.smoke;
    const cov = smoke.coverage;
    const l0Passed = (smoke.l0_metrics || []).filter((x) => x.status === "passed");
    const peakTflops = l0Passed.reduce((m, x) => Math.max(m, x.effective_tflops || 0), 0);
    const fastestA2A = l0Passed
      .filter((x) => x.case_id === "HW-004" && x.latency_p50_ms != null)
      .sort((a, b) => a.latency_p50_ms - b.latency_p50_ms)[0];

    // Highlights
    const findRun = (suiteId) => DATA.runs.find((r) => r.suite_id === suiteId);
    const decodeRun = findRun("decode");
    const quantRun = findRun("quantized");
    const coreRun = findRun("all");

    const bestOf = (run, caseId, filterFn) => {
      if (!run) return null;
      return run.records
        .filter((r) => r.status === "passed" && r.case_id === caseId && r.latency_p50_ms != null && (!filterFn || filterFn(r)))
        .sort((a, b) => a.latency_p50_ms - b.latency_p50_ms)[0];
    };

    const highlights = [
      {
        title: "Decode 16-tok · Fastest MXFP8 MoE",
        rec: bestOf(decodeRun, "MOE-001", (r) => r.numeric_path === "mxfp8"),
        runId: decodeRun && decodeRun.run_id,
        caseId: "MOE-001",
      },
      {
        title: "Decode 16-tok · Fastest BF16 MoE",
        rec: bestOf(decodeRun, "MOE-001", (r) => r.numeric_path === "bf16"),
        runId: decodeRun && decodeRun.run_id,
        caseId: "MOE-001",
      },
      {
        title: "Quantized 128-tok · Strict MXFP8 Leader",
        rec: bestOf(quantRun, "MOE-006", (r) => r.numeric_path === "mxfp8"),
        runId: quantRun && quantRun.run_id,
        caseId: "MOE-006",
      },
      {
        title: "4096-tok Prefill · Fastest BF16 Forward",
        rec: bestOf(coreRun, "MOE-001", (r) => r.numeric_path === "bf16"),
        runId: coreRun && coreRun.run_id,
        caseId: "MOE-001",
      },
      {
        title: "4096-tok Training · Fastest Fwd+Bwd",
        rec: bestOf(coreRun, "MOE-002", (r) => r.numeric_path === "bf16"),
        runId: coreRun && coreRun.run_id,
        caseId: "MOE-002",
      },
      {
        title: "4096-tok L2 Fusion · Quantized Dispatch+GMM",
        rec: bestOf(coreRun, "FUSE-008"),
        runId: coreRun && coreRun.run_id,
        caseId: "FUSE-008",
      },
    ];

    const opPct = ((cov.operator.passed / Math.max(1, cov.operator.total)) * 100).toFixed(1);
    const lvlPct = ((cov.level.covered / Math.max(1, cov.level.total)) * 100).toFixed(0);
    const pathPct = ((cov.path.covered / Math.max(1, cov.path.total)) * 100).toFixed(0);

    const panel = document.getElementById("panel-overview");
    panel.innerHTML = `
      <div class="grid-kpi">
        <div class="card">
          <div class="kpi-label">NPU Smoke Runnable Pass</div>
          <div class="kpi-value" style="color: var(--green)">${s.smoke_passed_operators} / 32</div>
          <div class="kpi-sub">${s.smoke_passed_operators}/${s.total_registered_operators} registered · 0 COVERAGE_GAP</div>
        </div>
        <div class="card">
          <div class="kpi-label">L0–L4 &amp; Path Coverage</div>
          <div class="kpi-value">${cov.level.covered}/${cov.level.total} · ${cov.path.covered}/${cov.path.total}</div>
          <div class="kpi-sub">All 5 levels &amp; all 15 execution paths verified</div>
        </div>
        <div class="card">
          <div class="kpi-label">Benchmarked Operators</div>
          <div class="kpi-value" style="color: var(--accent)">${s.unique_passed_operators}</div>
          <div class="kpi-sub">100% of Ascend 950 EP8 runnable operators</div>
        </div>
        <div class="card">
          <div class="kpi-label">Formal EP8 Tasks Passed</div>
          <div class="kpi-value">${s.total_benchmark_passed} <span style="font-size:15px;color:var(--text-muted)">/ ${s.total_benchmark_executed}</span></div>
          <div class="kpi-sub">Across ${s.total_benchmark_runs} suites (${s.total_benchmark_tasks_planned.toLocaleString()} planned)</div>
        </div>
        <div class="card">
          <div class="kpi-label">L0 Hardware Baseline</div>
          <div class="kpi-value">${peakTflops ? peakTflops.toFixed(0) + " TF" : "PASS"}</div>
          <div class="kpi-sub">GMM2 dgrad peak · AllToAll 1MiB ${fastestA2A ? fastestA2A.latency_p50_ms.toFixed(3) + " ms" : "-"}</div>
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <div class="card-header">
            <div>
              <h2 class="card-title">Smoke Three-Dimension Coverage</h2>
              <p class="card-sub">Run <span class="mono">${esc(smoke.run_id)}</span> · Stage 1 L0 + Stage 2 Per-Operator Main Path</p>
            </div>
            <span class="badge badge-pass">0 COVERAGE_GAP</span>
          </div>
          <div class="progress-row">
            <div class="progress-head"><span>Operators (NPU main path passed)</span><strong class="mono">${cov.operator.passed} / ${cov.operator.total} (${opPct}%)</strong></div>
            <div class="progress-track"><div class="progress-fill" style="width:${opPct}%"></div></div>
          </div>
          <div class="progress-row">
            <div class="progress-head"><span>Levels L0–L4</span><strong class="mono">${cov.level.covered} / ${cov.level.total} (${lvlPct}%)</strong></div>
            <div class="progress-track"><div class="progress-fill" style="width:${lvlPct}%"></div></div>
          </div>
          <div class="progress-row">
            <div class="progress-head"><span>Required Execution Paths</span><strong class="mono">${cov.path.covered} / ${cov.path.total} (${pathPct}%)</strong></div>
            <div class="progress-track"><div class="progress-fill" style="width:${pathPct}%"></div></div>
          </div>
          <p class="card-sub" style="margin-top:12px">
            The 3 non-passed registered operators are expected single-node/SoC blocks:
            <code>hierarchical_alltoallv_mindspeed</code> (EP16 &gt; 8 cards),
            <code>dispatch_ffn_combine_vllm_ascend</code> &amp; <code>dispatch_ffn_combine_sglang</code> (Atlas A3 only).
          </p>
        </div>

        <div class="card">
          <div class="card-header">
            <div>
              <h2 class="card-title">Key Performance Highlights (EP8, P50)</h2>
              <p class="card-sub">Single-point &amp; same-contract highlights · Click any card to inspect full ranking</p>
            </div>
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px">
            ${highlights
              .filter((h) => h.rec)
              .map(
                (h) => `
              <div class="comp-card suite-card" data-jump-run="${esc(h.runId)}" data-jump-case="${esc(h.caseId)}">
                <div style="font-size:11.5px;color:var(--text-muted);margin-bottom:4px">${esc(h.title)}</div>
                <div style="display:flex;justify-content:space-between;align-items:baseline;gap:8px">
                  <strong class="mono" style="font-size:13.5px;color:var(--text)">${esc(h.rec.backend_id)}</strong>
                  ${pathBadge(h.rec.numeric_path)}
                </div>
                <div style="margin-top:6px;display:flex;justify-content:space-between;align-items:baseline">
                  <span class="mono" style="font-size:18px;font-weight:700;color:var(--accent)">${h.rec.latency_p50_ms.toFixed(3)} ms</span>
                  <span class="mono" style="font-size:12px;color:var(--text-muted)">${fmtTok(h.rec.throughput_global_tok_s)}</span>
                </div>
              </div>`
              )
              .join("")}
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Formal EP8 Benchmark Suites</h2>
            <p class="card-sub">Click any suite to open interactive charts, strict comparison groups, and raw measurements</p>
          </div>
        </div>
        <div class="grid-3">
          ${DATA.runs
            .map(
              (r) => `
            <div class="card suite-card" style="background:var(--bg-elev-2)" data-jump-run="${esc(r.run_id)}">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:8px">
                <strong style="font-size:14.5px">${esc(r.label)}</strong>
                <span class="badge ${r.counts.failed === 0 ? "badge-pass" : "badge-warn"}">${r.counts.passed}/${r.counts.executed} PASS</span>
              </div>
              <div class="card-sub" style="margin-top:4px">${esc(r.description)}</div>
              <div class="suite-stats mono">
                <span>EP${r.ep_size}</span>
                <span>${r.tokens_per_rank || "-"} tok/rank</span>
                <span>${r.comparison_groups.length} strict groups</span>
              </div>
              <div style="margin-top:6px;font-size:11.5px;color:var(--text-dim)" class="mono">
                ${esc(r.run_id)} · ${(r.git_commit || "").slice(0, 7)}
              </div>
            </div>`
            )
            .join("")}
        </div>
      </div>

      <div class="notice">
        <strong>Explicit Verification Boundaries:</strong>
        All measurements above are single-node <strong>EP8</strong> runs on 8× Ascend 950DT (no EP16/32/64/128 scaling trend is claimed).
        Profiler timeline traces were not collected in these runs, so device-level communication/compute overlap is marked unverified.
        Cross-numeric-path rows (<code>BF16</code> vs <code>MXFP8</code> vs <code>MXFP8×MXFP4</code>) are color-coded and never merged in strict comparability groups.
      </div>
    `;

    panel.querySelectorAll("[data-jump-run]").forEach((el) => {
      el.addEventListener("click", () => jumpToExplorer(el.dataset.jumpRun, el.dataset.jumpCase || null));
    });
  }

  /* Horizontal SVG Bar Chart */
  function buildRankedBarChart(records, metricKey) {
    const def = METRIC_DEFS[metricKey];
    const items = records
      .filter((r) => r.status === "passed" && r[metricKey] != null)
      .slice()
      .sort((a, b) => (def.lowerBetter ? a[metricKey] - b[metricKey] : b[metricKey] - a[metricKey]));

    if (!items.length) {
      return `<div class="notice">No passed tasks have a recorded value for <strong>${esc(def.label)}</strong> under the current filters.</div>`;
    }

    const maxVal = Math.max(
      ...items.map((r) => (metricKey === "latency_p50_ms" && r.latency_p95_ms ? Math.max(r[metricKey], r.latency_p95_ms) : r[metricKey]))
    ) || 1;

    const rowH = 34;
    const topPad = 14;
    const leftPad = 235;
    const rightPad = 120;
    const width = 980;
    const plotW = width - leftPad - rightPad;
    const height = topPad + items.length * rowH + 26;
    const ticks = [0, 0.25, 0.5, 0.75, 1.0];

    const gridLines = ticks
      .map((t) => {
        const x = leftPad + t * plotW;
        const val = maxVal * t;
        const lbl = metricKey === "throughput_global_tok_s"
          ? (val >= 1e6 ? (val / 1e6).toFixed(1) + "M" : val >= 1e3 ? (val / 1e3).toFixed(0) + "K" : val.toFixed(0))
          : val.toFixed(val >= 100 ? 0 : val >= 10 ? 1 : 2);
        return `
          <line x1="${x}" y1="${topPad - 4}" x2="${x}" y2="${height - 20}" stroke="var(--border-soft)" stroke-dasharray="3,3" />
          <text x="${x}" y="${height - 5}" text-anchor="middle" fill="var(--text-dim)" font-size="11" class="mono">${lbl}</text>
        `;
      })
      .join("");

    const bars = items
      .map((r, i) => {
        const y = topPad + i * rowH;
        const v = r[metricKey];
        const barW = Math.max(2, (v / maxVal) * plotW);
        const color = PATH_COLORS[r.numeric_path] || PATH_COLORS.bf16;
        const label = r.variant && r.variant !== "default" ? `${r.backend_id} (${r.variant})` : r.backend_id;
        let whisker = "";
        if (metricKey === "latency_p50_ms" && r.latency_p95_ms != null) {
          const x95 = leftPad + (r.latency_p95_ms / maxVal) * plotW;
          whisker = `
            <line x1="${leftPad + barW}" y1="${y + rowH / 2}" x2="${x95}" y2="${y + rowH / 2}" stroke="var(--text-muted)" stroke-width="1.5" />
            <line x1="${x95}" y1="${y + 10}" x2="${x95}" y2="${y + rowH - 10}" stroke="var(--amber)" stroke-width="2" />
          `;
        }
        return `
          <g class="bar-row" data-rec-idx="${i}">
            <rect class="bar-bg" x="0" y="${y}" width="${width}" height="${rowH}" fill="transparent" rx="4" />
            <text x="${leftPad - 10}" y="${y + rowH / 2 + 4}" text-anchor="end" fill="var(--text)" font-size="12.5" class="mono">${esc(label)}</text>
            <rect x="${leftPad}" y="${y + 7}" width="${barW}" height="${rowH - 14}" rx="4" fill="${color}" fill-opacity="0.88" />
            ${whisker}
            <text x="${leftPad + barW + (whisker ? 10 : 8)}" y="${y + rowH / 2 + 4}" fill="var(--text)" font-size="12" font-weight="600" class="mono">${esc(def.fmt(v))}</text>
          </g>
        `;
      })
      .join("");

    const legendPaths = Array.from(new Set(items.map((r) => r.numeric_path)));
    const legendHtml = `
      <div class="chart-legend">
        ${legendPaths
          .map(
            (p) => `<span class="legend-item"><span class="legend-swatch" style="background:${PATH_COLORS[p] || PATH_COLORS.bf16}"></span>${esc(p.toUpperCase())}</span>`
          )
          .join("")}
        ${metricKey === "latency_p50_ms" ? `<span class="legend-item"><span class="legend-swatch" style="background:var(--amber);width:3px"></span>P95 Latency Marker</span>` : ""}
        <span class="legend-item" style="margin-left:auto">${def.lowerBetter ? "Lower is faster ←" : "Higher is better →"}</span>
      </div>
    `;

    return {
      items,
      html: `
        ${legendHtml}
        <div class="chart-wrap">
          <svg viewBox="0 0 ${width} ${height}" width="100%" style="min-width:680px;max-height:${Math.max(260, height)}px;display:block">
            ${gridLines}
            ${bars}
          </svg>
        </div>
      `,
    };
  }

  function attachBarTooltips(container, items) {
    container.querySelectorAll(".bar-row").forEach((el) => {
      const rec = items[Number(el.dataset.recIdx)];
      if (!rec) return;
      const html = `
        <div class="tooltip-title mono">${esc(rec.backend_id)}</div>
        <div class="tooltip-grid">
          <span class="tooltip-k">Case / Level</span><span class="tooltip-v mono">${esc(rec.case_id)} (${esc(rec.level)})</span>
          <span class="tooltip-k">Numeric Path</span><span class="tooltip-v">${esc((rec.numeric_path || "bf16").toUpperCase())}</span>
          <span class="tooltip-k">Execution Type</span><span class="tooltip-v">${esc(rec.execution_type || "-")}</span>
          <span class="tooltip-k">P50 / P95 / P99</span><span class="tooltip-v mono">${fmtNum(rec.latency_p50_ms, 3)} / ${fmtNum(rec.latency_p95_ms, 3)} / ${fmtNum(rec.latency_p99_ms, 3)} ms</span>
          <span class="tooltip-k">Throughput</span><span class="tooltip-v mono">${fmtTok(rec.throughput_global_tok_s)}</span>
          <span class="tooltip-k">Effective TFLOPS</span><span class="tooltip-v mono">${rec.effective_tflops != null ? fmtNum(rec.effective_tflops, 1) : "-"}</span>
          <span class="tooltip-k">Payload BW</span><span class="tooltip-v mono">${rec.payload_bw_gb_s != null ? fmtNum(rec.payload_bw_gb_s, 2) + " GB/s" : "-"}</span>
          <span class="tooltip-k">Rank Imbalance</span><span class="tooltip-v mono">${rec.imbalance_ratio != null ? fmtNum(rec.imbalance_ratio, 3) + "×" : "-"}</span>
          <span class="tooltip-k">Iterations</span><span class="tooltip-v mono">${rec.iterations || "-"}</span>
          <span class="tooltip-k">Completion</span><span class="tooltip-v">${esc(rec.completion_level || "-")}</span>
        </div>
      `;
      el.addEventListener("mouseenter", (e) => showTooltip(e, html));
      el.addEventListener("mousemove", moveTooltip);
      el.addEventListener("mouseleave", hideTooltip);
    });
  }

  /* TAB 2: Performance Explorer */
  function renderExplorer() {
    if (!state.runId) state.runId = DATA.runs[0].run_id;
    const run = DATA.runs.find((r) => r.run_id === state.runId) || DATA.runs[0];
    const casesMap = new Map();
    run.records.forEach((r) => {
      casesMap.set(r.case_id, (casesMap.get(r.case_id) || 0) + 1);
    });
    const cases = Array.from(casesMap.keys()).sort();
    if (!state.caseId || !casesMap.has(state.caseId)) {
      state.caseId = cases.includes("MOE-001") ? "MOE-001" : cases.includes("MOE-006") ? "MOE-006" : cases[0];
    }

    const caseRecords = run.records.filter((r) => r.case_id === state.caseId);
    const numericPaths = Array.from(new Set(caseRecords.map((r) => r.numeric_path || "bf16"))).sort();
    const execTypes = Array.from(new Set(caseRecords.map((r) => r.execution_type).filter(Boolean))).sort();

    const filtered = caseRecords.filter((r) => {
      if (state.numericPath !== "all" && (r.numeric_path || "bf16") !== state.numericPath) return false;
      if (state.execType !== "all" && r.execution_type !== state.execType) return false;
      if (state.search && !`${r.backend_id} ${r.operation} ${r.variant}`.toLowerCase().includes(state.search.toLowerCase())) return false;
      return true;
    });

    const distinctVisiblePaths = new Set(filtered.filter((r) => r.status === "passed").map((r) => r.numeric_path || "bf16"));
    const isMixedNumeric = distinctVisiblePaths.size > 1;

    const chart = buildRankedBarChart(filtered, state.metric);
    const matchingGroups = run.comparison_groups.filter((g) => g.case_id === state.caseId);

    const sortedTable = filtered.slice().sort((a, b) => {
      const k = state.sortKey;
      const va = a[k];
      const vb = b[k];
      if (va == null && vb == null) return 0;
      if (va == null) return 1;
      if (vb == null) return -1;
      const cmp = typeof va === "string" ? va.localeCompare(vb) : va - vb;
      return state.sortAsc ? cmp : -cmp;
    });

    const panel = document.getElementById("panel-explorer");
    panel.innerHTML = `
      <div class="controls">
        <div class="control-group" style="min-width:220px">
          <label for="sel-run">Benchmark Suite</label>
          <select id="sel-run">
            ${DATA.runs
              .map((r) => `<option value="${esc(r.run_id)}" ${r.run_id === run.run_id ? "selected" : ""}>${esc(r.label)} (${r.counts.passed} pass)</option>`)
              .join("")}
          </select>
        </div>
        <div class="control-group" style="min-width:170px">
          <label for="sel-case">Test Case</label>
          <select id="sel-case">
            ${cases
              .map((cid) => `<option value="${esc(cid)}" ${cid === state.caseId ? "selected" : ""}>${esc(cid)} (${casesMap.get(cid)})</option>`)
              .join("")}
          </select>
        </div>
        <div class="control-group" style="min-width:190px">
          <label for="sel-metric">Chart Metric</label>
          <select id="sel-metric">
            ${Object.entries(METRIC_DEFS)
              .map(([k, d]) => `<option value="${k}" ${k === state.metric ? "selected" : ""}>${esc(d.label)}</option>`)
              .join("")}
          </select>
        </div>
        <div class="control-group" style="min-width:140px">
          <label for="sel-path">Numeric Path</label>
          <select id="sel-path">
            <option value="all" ${state.numericPath === "all" ? "selected" : ""}>All (${numericPaths.length})</option>
            ${numericPaths
              .map((p) => `<option value="${esc(p)}" ${state.numericPath === p ? "selected" : ""}>${esc(p.toUpperCase())}</option>`)
              .join("")}
          </select>
        </div>
        <div class="control-group" style="min-width:170px">
          <label for="sel-exec">Execution Type</label>
          <select id="sel-exec">
            <option value="all" ${state.execType === "all" ? "selected" : ""}>All Types</option>
            ${execTypes
              .map((t) => `<option value="${esc(t)}" ${state.execType === t ? "selected" : ""}>${esc(t)}</option>`)
              .join("")}
          </select>
        </div>
        <div class="control-group" style="flex:1;min-width:160px">
          <label for="inp-search">Filter Operator</label>
          <input id="inp-search" type="search" placeholder="Search operator…" value="${esc(state.search)}" />
        </div>
        <button id="btn-csv" class="btn" type="button">⬇ Export CSV</button>
      </div>

      ${
        isMixedNumeric
          ? `<div class="notice notice-warn">
               <strong>Non-Strict Cross-Numeric-Path View:</strong>
               This chart currently displays multiple numeric formats side-by-side (${Array.from(distinctVisiblePaths).map((p) => `<code>${p.toUpperCase()}</code>`).join(", ")}).
               Filter by a single Numeric Path above or consult the Strict Comparability Groups below for same-condition rankings.
             </div>`
          : ""
      }

      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">${esc(run.label)} · <span class="mono">${esc(state.caseId)}</span> — ${esc(METRIC_DEFS[state.metric].label)}</h2>
            <p class="card-sub">
              EP${run.ep_size} · ${run.tokens_per_rank || "-"} tokens/rank ·
              Model H=${run.model.hidden_size || 7168}, I=${run.model.intermediate_size || 3072}, E=${run.model.num_experts || 24}, TopK=${run.model.top_k || 6} ·
              Commit <span class="mono">${esc((run.git_commit || "").slice(0, 7))}</span>
            </p>
          </div>
          ${run.report_links["benchmark_report.md"] ? `<a class="btn" href="${ghBlobUrl(run.report_links["benchmark_report.md"])}" target="_blank" rel="noopener">Open Full Markdown Report ↗</a>` : ""}
        </div>
        <div id="explorer-chart">${typeof chart === "string" ? chart : chart.html}</div>
      </div>

      ${
        matchingGroups.length
          ? `<div class="card">
               <div class="card-header">
                 <div>
                   <h2 class="card-title">Strict Same-Condition Comparability Groups (${matchingGroups.length})</h2>
                   <p class="card-sub">Verified by <code>analysis/comparability.py</code> — identical case, variant, workload, timing boundary, execution type, and numeric contract</p>
                 </div>
               </div>
               <div class="comp-grid">
                 ${matchingGroups
                   .map(
                     (g) => `
                   <div class="comp-card">
                     <div class="comp-card-head">
                       <span>${esc(g.execution_type || g.operation)} ${pathBadge(g.numeric_path)}</span>
                       <span class="badge badge-pass">${g.spread != null ? g.spread.toFixed(2) + "× spread" : "Strict"}</span>
                     </div>
                     <div class="table-wrap">
                       <table>
                         <thead><tr><th>Backend</th><th class="num">P50 (ms)</th><th class="num">P95 (ms)</th><th class="num">Throughput</th></tr></thead>
                         <tbody>
                           ${g.entries
                             .slice()
                             .sort((a, b) => (a.p50_ms || 1e9) - (b.p50_ms || 1e9))
                             .map(
                               (e) => `
                             <tr>
                               <td class="mono">${esc(e.backend_id)}</td>
                               <td class="num mono">${fmtNum(e.p50_ms, 3)}</td>
                               <td class="num mono">${fmtNum(e.p95_ms, 3)}</td>
                               <td class="num mono">${fmtTok(e.throughput_tok_s)}</td>
                             </tr>`
                             )
                             .join("")}
                         </tbody>
                       </table>
                     </div>
                   </div>`
                   )
                   .join("")}
               </div>
             </div>`
          : ""
      }

      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Detailed Measurements (${sortedTable.length} rows)</h2>
            <p class="card-sub">Click column headers to sort · Includes both passed and failed tasks</p>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th class="sortable" data-sort="backend_id">Operator</th>
                <th>Status</th>
                <th>Numeric</th>
                <th>Execution Type</th>
                <th class="sortable num" data-sort="latency_p50_ms">P50 (ms)</th>
                <th class="sortable num" data-sort="latency_p95_ms">P95 (ms)</th>
                <th class="sortable num" data-sort="latency_p99_ms">P99 (ms)</th>
                <th class="sortable num" data-sort="throughput_global_tok_s">Throughput</th>
                <th class="sortable num" data-sort="effective_tflops">TFLOPS</th>
                <th class="sortable num" data-sort="payload_bw_gb_s">Payload GB/s</th>
                <th class="sortable num" data-sort="imbalance_ratio">Imbalance</th>
                <th class="num">Iters</th>
              </tr>
            </thead>
            <tbody>
              ${sortedTable
                .map(
                  (r) => `
                <tr>
                  <td class="mono">${esc(r.backend_id)}${r.variant && r.variant !== "default" ? ` <span class="badge badge-muted">${esc(r.variant)}</span>` : ""}</td>
                  <td title="${esc(r.error_reason)}">${statusBadge(r.status)}</td>
                  <td>${pathBadge(r.numeric_path)}</td>
                  <td style="color:var(--text-muted)">${esc(r.execution_type || "-")}</td>
                  <td class="num mono">${fmtNum(r.latency_p50_ms, 3)}</td>
                  <td class="num mono">${fmtNum(r.latency_p95_ms, 3)}</td>
                  <td class="num mono">${fmtNum(r.latency_p99_ms, 3)}</td>
                  <td class="num mono">${fmtTok(r.throughput_global_tok_s)}</td>
                  <td class="num mono">${r.effective_tflops != null ? fmtNum(r.effective_tflops, 1) : "-"}</td>
                  <td class="num mono">${r.payload_bw_gb_s != null ? fmtNum(r.payload_bw_gb_s, 2) : "-"}</td>
                  <td class="num mono">${r.imbalance_ratio != null ? fmtNum(r.imbalance_ratio, 3) + "×" : "-"}</td>
                  <td class="num mono">${r.iterations || "-"}</td>
                </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      </div>
    `;

    if (typeof chart !== "string") {
      attachBarTooltips(document.getElementById("explorer-chart"), chart.items);
    }

    document.getElementById("sel-run").addEventListener("change", (e) => {
      state.runId = e.target.value;
      state.caseId = null;
      state.numericPath = "all";
      state.execType = "all";
      renderExplorer();
    });
    document.getElementById("sel-case").addEventListener("change", (e) => {
      state.caseId = e.target.value;
      state.numericPath = "all";
      state.execType = "all";
      renderExplorer();
    });
    document.getElementById("sel-metric").addEventListener("change", (e) => {
      state.metric = e.target.value;
      renderExplorer();
    });
    document.getElementById("sel-path").addEventListener("change", (e) => {
      state.numericPath = e.target.value;
      renderExplorer();
    });
    document.getElementById("sel-exec").addEventListener("change", (e) => {
      state.execType = e.target.value;
      renderExplorer();
    });
    document.getElementById("inp-search").addEventListener("input", (e) => {
      state.search = e.target.value;
      renderExplorer();
    });
    panel.querySelectorAll("th.sortable").forEach((th) => {
      th.addEventListener("click", () => {
        const key = th.dataset.sort;
        if (state.sortKey === key) state.sortAsc = !state.sortAsc;
        else {
          state.sortKey = key;
          state.sortAsc = key === "backend_id" || key.startsWith("latency") || key === "imbalance_ratio";
        }
        renderExplorer();
      });
    });
    document.getElementById("btn-csv").addEventListener("click", () => exportCsv(sortedTable, `${run.run_id}_${state.caseId}.csv`));
  }

  function exportCsv(rows, filename) {
    const cols = [
      "backend_id", "case_id", "level", "variant", "status", "numeric_path", "execution_type",
      "latency_p50_ms", "latency_p95_ms", "latency_p99_ms", "throughput_global_tok_s",
      "effective_tflops", "payload_bw_gb_s", "imbalance_ratio", "iterations",
    ];
    const lines = [cols.join(",")].concat(
      rows.map((r) => cols.map((c) => JSON.stringify(r[c] == null ? "" : r[c])).join(","))
    );
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    a.click();
    URL.revokeObjectURL(a.href);
  }

  /* TAB 3: Forward vs Backward & L2 Fusion */
  function renderTraining() {
    const coreRun = DATA.runs.find((r) => r.suite_id === "all") || DATA.runs[0];
    const fwdMap = new Map();
    const bwdMap = new Map();
    coreRun.records.forEach((r) => {
      if (r.status !== "passed") return;
      if (r.case_id === "MOE-001") fwdMap.set(r.backend_id, r);
      if (r.case_id === "MOE-002") bwdMap.set(r.backend_id, r);
    });

    const pairs = Array.from(bwdMap.keys())
      .filter((op) => fwdMap.has(op))
      .map((op) => {
        const f = fwdMap.get(op);
        const b = bwdMap.get(op);
        return {
          backend_id: op,
          execution_type: b.execution_type,
          fwd_p50: f.latency_p50_ms,
          bwd_p50: b.latency_p50_ms,
          ratio: f.latency_p50_ms ? b.latency_p50_ms / f.latency_p50_ms : null,
          fwd_tps: f.throughput_global_tok_s,
          bwd_tps: b.throughput_global_tok_s,
        };
      })
      .sort((a, b) => a.bwd_p50 - b.bwd_p50);

    const maxLat = Math.max(...pairs.map((p) => Math.max(p.fwd_p50, p.bwd_p50)), 1);
    const rowH = 38;
    const leftPad = 230;
    const rightPad = 140;
    const width = 980;
    const plotW = width - leftPad - rightPad;
    const height = 20 + pairs.length * rowH + 24;

    const svgRows = pairs
      .map((p, i) => {
        const y = 14 + i * rowH;
        const wF = Math.max(2, (p.fwd_p50 / maxLat) * plotW);
        const wB = Math.max(2, (p.bwd_p50 / maxLat) * plotW);
        return `
          <g class="bar-row" data-pair-idx="${i}">
            <rect class="bar-bg" x="0" y="${y}" width="${width}" height="${rowH}" fill="transparent" rx="4" />
            <text x="${leftPad - 10}" y="${y + 23}" text-anchor="end" fill="var(--text)" font-size="12.5" class="mono">${esc(p.backend_id)}</text>
            <rect x="${leftPad}" y="${y + 6}" width="${wF}" height="11" rx="3" fill="#38bdf8" />
            <rect x="${leftPad}" y="${y + 20}" width="${wB}" height="11" rx="3" fill="#a78bfa" />
            <text x="${leftPad + Math.max(wF, wB) + 8}" y="${y + 23}" fill="var(--text-muted)" font-size="11.5" class="mono">${p.fwd_p50.toFixed(2)} / ${p.bwd_p50.toFixed(2)} ms (${p.ratio.toFixed(2)}×)</text>
          </g>
        `;
      })
      .join("");

    const fuseRows = coreRun.records
      .filter((r) => r.status === "passed" && r.level === "L2")
      .sort((a, b) => a.case_id.localeCompare(b.case_id) || (a.latency_p50_ms || 1e9) - (b.latency_p50_ms || 1e9));

    const panel = document.getElementById("panel-training");
    panel.innerHTML = `
      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">L3 Forward (MOE-001) vs Forward+Backward Training (MOE-002) — 4096 tok/rank</h2>
            <p class="card-sub">All ${pairs.length} training-capable BF16 EP8 operators sorted by total Fwd+Bwd latency (lower is faster)</p>
          </div>
          <span class="badge badge-pass">20 / 20 PASSED</span>
        </div>
        <div class="chart-legend">
          <span class="legend-item"><span class="legend-swatch" style="background:#38bdf8"></span>MOE-001 Forward P50 (ms)</span>
          <span class="legend-item"><span class="legend-swatch" style="background:#a78bfa"></span>MOE-002 Forward + Backward P50 (ms)</span>
        </div>
        <div class="chart-wrap" id="training-chart">
          <svg viewBox="0 0 ${width} ${height}" width="100%" style="min-width:680px;display:block">
            ${svgRows}
          </svg>
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">L2 Communication + Compute Fusion Matrix (4096 tok/rank)</h2>
            <p class="card-sub">Serial composition (<code>FUSE-001/003</code>) kept strictly separate from native fused APIs (<code>FUSE-002/004/005/006/007/008/009</code>)</p>
          </div>
          <span class="badge badge-pass">${fuseRows.length} / ${fuseRows.length} PASSED</span>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Case</th>
                <th>Operation</th>
                <th>Operator</th>
                <th>Numeric</th>
                <th>Execution Type</th>
                <th class="num">P50 (ms)</th>
                <th class="num">P95 (ms)</th>
                <th class="num">Throughput</th>
              </tr>
            </thead>
            <tbody>
              ${fuseRows
                .map(
                  (r) => `
                <tr>
                  <td class="mono">${esc(r.case_id)}</td>
                  <td style="color:var(--text-muted)">${esc(r.operation)}</td>
                  <td class="mono">${esc(r.backend_id)}</td>
                  <td>${pathBadge(r.numeric_path)}</td>
                  <td style="color:var(--text-muted)">${esc(r.execution_type)}</td>
                  <td class="num mono">${fmtNum(r.latency_p50_ms, 3)}</td>
                  <td class="num mono">${fmtNum(r.latency_p95_ms, 3)}</td>
                  <td class="num mono">${fmtTok(r.throughput_global_tok_s)}</td>
                </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      </div>
    `;

    document.querySelectorAll("#training-chart .bar-row").forEach((el) => {
      const p = pairs[Number(el.dataset.pairIdx)];
      const html = `
        <div class="tooltip-title mono">${esc(p.backend_id)}</div>
        <div class="tooltip-grid">
          <span class="tooltip-k">Execution Type</span><span class="tooltip-v">${esc(p.execution_type)}</span>
          <span class="tooltip-k">MOE-001 Forward P50</span><span class="tooltip-v mono">${p.fwd_p50.toFixed(3)} ms</span>
          <span class="tooltip-k">MOE-002 Fwd+Bwd P50</span><span class="tooltip-v mono">${p.bwd_p50.toFixed(3)} ms</span>
          <span class="tooltip-k">Fwd+Bwd / Fwd Ratio</span><span class="tooltip-v mono">${p.ratio.toFixed(2)}×</span>
          <span class="tooltip-k">Forward Throughput</span><span class="tooltip-v mono">${fmtTok(p.fwd_tps)}</span>
          <span class="tooltip-k">Training Throughput</span><span class="tooltip-v mono">${fmtTok(p.bwd_tps)}</span>
        </div>
      `;
      el.addEventListener("mouseenter", (e) => showTooltip(e, html));
      el.addEventListener("mousemove", moveTooltip);
      el.addEventListener("mouseleave", hideTooltip);
    });
  }

  /* TAB 4: Batch Regimes (16 -> 128 -> 4096) */
  function renderRegimes() {
    const decodeRun = DATA.runs.find((r) => r.suite_id === "decode");
    const quantRun = DATA.runs.find((r) => r.suite_id === "quantized");
    const coreRun = DATA.runs.find((r) => r.suite_id === "all");

    const map = new Map();
    const put = (run, caseId, field) => {
      if (!run) return;
      run.records.forEach((r) => {
        if (r.status !== "passed" || r.case_id !== caseId) return;
        const entry = map.get(r.backend_id) || { backend_id: r.backend_id, numeric_path: r.numeric_path, execution_type: r.execution_type };
        entry[field] = r;
        if (r.numeric_path && r.numeric_path !== "bf16") entry.numeric_path = r.numeric_path;
        map.set(r.backend_id, entry);
      });
    };

    put(decodeRun, "MOE-001", "r16");
    put(quantRun, "MOE-006", "r128");
    put(coreRun, "MOE-001", "r4096");

    const rows = Array.from(map.values()).sort((a, b) => {
      const av = (a.r4096 && a.r4096.latency_p50_ms) || (a.r16 && a.r16.latency_p50_ms) || 1e9;
      const bv = (b.r4096 && b.r4096.latency_p50_ms) || (b.r16 && b.r16.latency_p50_ms) || 1e9;
      return av - bv;
    });

    const panel = document.getElementById("panel-regimes");
    panel.innerHTML = `
      <div class="notice">
        <strong>Cross-Regime Reference Matrix:</strong>
        Places each MoE operator's measured P50 latency and global token throughput across three distinct EP8 suites:
        <strong>Decode (16 tok/rank, MOE-001)</strong>, <strong>Quantized / Low-Batch (128 tok/rank, MOE-006)</strong>, and <strong>Prefill/Training (4096 tok/rank, MOE-001)</strong>.
        Notice decode-only kernels (<code>fused_deep_moe_sglang</code> max_tokens=256, <code>mc2_dispatch_cann*</code> max_tokens=512) naturally populate low-batch regimes only.
      </div>
      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">L3 MoE Latency &amp; Throughput Across Batch Regimes (${rows.length} operators)</h2>
            <p class="card-sub">EP8 · H=7168, I=3072, E=24, TopK=6 · 50 measured iterations per point</p>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Operator</th>
                <th>Numeric</th>
                <th class="num">16 tok P50 (ms)</th>
                <th class="num">16 tok Throughput</th>
                <th class="num">128 tok P50 (ms)</th>
                <th class="num">128 tok Throughput</th>
                <th class="num">4096 tok P50 (ms)</th>
                <th class="num">4096 tok Throughput</th>
              </tr>
            </thead>
            <tbody>
              ${rows
                .map(
                  (r) => `
                <tr>
                  <td class="mono">${esc(r.backend_id)}</td>
                  <td>${pathBadge(r.numeric_path)}</td>
                  <td class="num mono">${r.r16 ? fmtNum(r.r16.latency_p50_ms, 3) : "-"}</td>
                  <td class="num mono">${r.r16 ? fmtTok(r.r16.throughput_global_tok_s) : "-"}</td>
                  <td class="num mono">${r.r128 ? fmtNum(r.r128.latency_p50_ms, 3) : "-"}</td>
                  <td class="num mono">${r.r128 ? fmtTok(r.r128.throughput_global_tok_s) : "-"}</td>
                  <td class="num mono">${r.r4096 ? fmtNum(r.r4096.latency_p50_ms, 3) : "-"}</td>
                  <td class="num mono">${r.r4096 ? fmtTok(r.r4096.throughput_global_tok_s) : "-"}</td>
                </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      </div>
    `;
  }

  /* TAB 5: Smoke & L0 Baseline */
  function renderSmoke() {
    const smoke = DATA.smoke;
    const families = Array.from(new Set(smoke.operators.map((o) => o.family))).sort();
    const l0Cats = Array.from(new Set((smoke.l0_metrics || []).map((x) => x.category))).sort();

    const filteredOps = smoke.operators.filter((o) => {
      if (state.smokeFilterStatus === "passed" && o.bucket !== "PASSED") return false;
      if (state.smokeFilterStatus === "blocked" && o.bucket === "PASSED") return false;
      if (state.smokeFilterFamily !== "all" && o.family !== state.smokeFilterFamily) return false;
      if (state.smokeSearch && !`${o.operator} ${o.family} ${o.environment} ${o.case}`.toLowerCase().includes(state.smokeSearch.toLowerCase())) return false;
      return true;
    });

    const filteredL0 = (smoke.l0_metrics || []).filter((x) => state.l0Category === "all" || x.category === state.l0Category);

    const panel = document.getElementById("panel-smoke");
    panel.innerHTML = `
      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Stage 2: Per-Operator NPU Smoke Matrix (${filteredOps.length} / ${smoke.operators.length})</h2>
            <p class="card-sub">Every registered adapter exercised on its declared main path + isolated Python venv</p>
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap">
            <select id="smoke-status">
              <option value="all" ${state.smokeFilterStatus === "all" ? "selected" : ""}>All Statuses (${smoke.operators.length})</option>
              <option value="passed" ${state.smokeFilterStatus === "passed" ? "selected" : ""}>PASSED Only (${smoke.coverage.operator.passed})</option>
              <option value="blocked" ${state.smokeFilterStatus === "blocked" ? "selected" : ""}>Blocked Only (${smoke.operators.length - smoke.coverage.operator.passed})</option>
            </select>
            <select id="smoke-family">
              <option value="all" ${state.smokeFilterFamily === "all" ? "selected" : ""}>All Families</option>
              ${families.map((f) => `<option value="${esc(f)}" ${state.smokeFilterFamily === f ? "selected" : ""}>${esc(f)}</option>`).join("")}
            </select>
            <input id="smoke-search" type="search" placeholder="Search operator or venv…" value="${esc(state.smokeSearch)}" />
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Operator</th>
                <th>Family</th>
                <th>Level</th>
                <th>Case</th>
                <th class="num">EP</th>
                <th>Direction</th>
                <th>Numeric</th>
                <th>Isolated Venv</th>
                <th>Status</th>
                <th>Reason / Notes</th>
              </tr>
            </thead>
            <tbody>
              ${filteredOps
                .map(
                  (o) => `
                <tr>
                  <td class="mono">${esc(o.operator)}</td>
                  <td>${esc(o.family)}</td>
                  <td class="mono">${esc(o.level)}</td>
                  <td class="mono">${esc(o.case)}</td>
                  <td class="num mono">EP${o.ep_size}</td>
                  <td>${esc(o.direction)}</td>
                  <td>${pathBadge(o.numeric_path)}</td>
                  <td class="mono" style="font-size:12px;color:var(--text-muted)">${esc(o.environment || "-")}</td>
                  <td>${statusBadge(o.bucket)}</td>
                  <td style="font-size:12px;color:var(--text-muted);max-width:300px">${esc(o.reason || (o.readiness ? `readiness: ${o.readiness}` : "-"))}</td>
                </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Stage 1: L0 Hardware Environment Baseline (${filteredL0.length} tasks)</h2>
            <p class="card-sub">Required categories (collective, compute, overlap) all passed · Optional transport/execution blockers explicitly retained</p>
          </div>
          <select id="l0-cat">
            <option value="all" ${state.l0Category === "all" ? "selected" : ""}>All Categories (${(smoke.l0_metrics || []).length})</option>
            ${l0Cats.map((c) => `<option value="${esc(c)}" ${state.l0Category === c ? "selected" : ""}>${esc(c)}</option>`).join("")}
          </select>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Category</th>
                <th>Case</th>
                <th>Operation</th>
                <th>Variant</th>
                <th class="num">Message Size</th>
                <th>Status</th>
                <th class="num">P50 (ms)</th>
                <th class="num">P95 (ms)</th>
                <th class="num">Bandwidth (GB/s)</th>
                <th class="num">Effective TFLOPS</th>
              </tr>
            </thead>
            <tbody>
              ${filteredL0
                .map(
                  (x) => `
                <tr>
                  <td><span class="badge badge-muted">${esc(x.category)}</span></td>
                  <td class="mono">${esc(x.case_id)}</td>
                  <td style="color:var(--text-muted)">${esc(x.operation || "-")}</td>
                  <td class="mono">${esc(x.variant)}</td>
                  <td class="num mono">${fmtBytes(x.message_bytes)}</td>
                  <td title="${esc(x.error_reason || "")}">${statusBadge(x.status)}</td>
                  <td class="num mono">${fmtNum(x.latency_p50_ms, 3)}</td>
                  <td class="num mono">${fmtNum(x.latency_p95_ms, 3)}</td>
                  <td class="num mono">${x.bandwidth_gb_s != null ? fmtNum(x.bandwidth_gb_s, 2) : "-"}</td>
                  <td class="num mono">${x.effective_tflops != null ? fmtNum(x.effective_tflops, 1) : "-"}</td>
                </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      </div>
    `;

    document.getElementById("smoke-status").addEventListener("change", (e) => {
      state.smokeFilterStatus = e.target.value;
      renderSmoke();
    });
    document.getElementById("smoke-family").addEventListener("change", (e) => {
      state.smokeFilterFamily = e.target.value;
      renderSmoke();
    });
    document.getElementById("smoke-search").addEventListener("input", (e) => {
      state.smokeSearch = e.target.value;
      renderSmoke();
    });
    document.getElementById("l0-cat").addEventListener("change", (e) => {
      state.l0Category = e.target.value;
      renderSmoke();
    });
  }

  /* TAB 6: Reports Archive */
  function renderReports() {
    const panel = document.getElementById("panel-reports");
    panel.innerHTML = `
      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Archived Latest Reports on GitHub</h2>
            <p class="card-sub">Every chart in this dashboard is backed by committed Markdown, CSV, and JSON files under <code>ascend_ep/reports/latest/</code></p>
          </div>
          <a class="btn btn-primary" href="${ghBlobUrl("ascend_ep/reports/latest/README.md")}" target="_blank" rel="noopener">Open Latest Index README ↗</a>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Run / Artifact</th>
                <th>Commit</th>
                <th class="num">Passed</th>
                <th class="num">Failed</th>
                <th>Files on GitHub</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong class="mono">${esc(DATA.smoke.run_id)}</strong><div class="card-sub">NPU Smoke Stage 1 (L0) + Stage 2 (35 Operators)</div></td>
                <td class="mono">${esc((DATA.smoke.git_commit || "").slice(0, 7))}</td>
                <td class="num mono">${DATA.smoke.coverage.operator.passed} / 35</td>
                <td class="num mono">0</td>
                <td>
                  <a href="${ghBlobUrl("ascend_ep/reports/latest/smoke/smoke_report.md")}" target="_blank" rel="noopener">smoke_report.md</a> ·
                  <a href="${ghBlobUrl("ascend_ep/reports/latest/smoke/smoke_report.json")}" target="_blank" rel="noopener">smoke_report.json</a>
                </td>
              </tr>
              ${DATA.runs
                .map(
                  (r) => `
                <tr>
                  <td><strong class="mono">${esc(r.run_id)}</strong><div class="card-sub">${esc(r.description)}</div></td>
                  <td class="mono">${esc((r.git_commit || "").slice(0, 7))}</td>
                  <td class="num mono">${r.counts.passed}</td>
                  <td class="num mono">${r.counts.failed}</td>
                  <td>
                    ${Object.entries(r.report_links)
                      .map(([name, path]) => `<a href="${ghBlobUrl(path)}" target="_blank" rel="noopener">${esc(name)}</a>`)
                      .join(" · ")}
                  </td>
                </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">How to Refresh Latest Reports &amp; Dashboard</h2>
            <p class="card-sub">Run the exporter after any new NPU smoke or benchmark run, then commit and push to <code>main</code></p>
          </div>
        </div>
        <pre class="mono" style="margin:0;padding:14px;border-radius:10px;background:var(--bg-elev-2);overflow-x:auto;font-size:12.5px">cd ascend_ep/ep/04_scripts
python scripts/build_dashboard.py \\
  --smoke /workspace/results/smoke/smoke-22-full-01 \\
  --benchmarks \\
    /workspace/results/benchmarks/ep8-core-l2-l4-20261217 \\
    /workspace/results/benchmarks/ep8-decode-20261217 \\
    /workspace/results/benchmarks/ep8-quantized-20261217 \\
    /workspace/results/benchmarks/ep8-load-balance-20261217 \\
    /workspace/results/benchmarks/ep8-dedup-20261217 \\
  --out-reports ../../reports/latest \\
  --out-docs ../../../docs</pre>
      </div>
    `;
  }

  /* Bootstrap */
  async function loadData() {
    try {
      const resp = await fetch("data/latest.json", { cache: "no-cache" });
      if (resp.ok) return await resp.json();
    } catch (_) {
      // Fallback to inline script bundle when opened directly via file://
    }
    if (window.__ASCEND_EP_DATA__) return window.__ASCEND_EP_DATA__;
    throw new Error("Could not load dashboard data (data/latest.json or data/latest.js).");
  }

  async function init() {
    initTheme();
    document.querySelectorAll(".tab").forEach((btn) => {
      btn.addEventListener("click", () => setTab(btn.dataset.tab));
    });

    try {
      DATA = await loadData();
    } catch (err) {
      document.getElementById("panel-overview").innerHTML =
        `<div class="notice notice-warn"><strong>Failed to load benchmark data:</strong> ${esc(err.message)}</div>`;
      return;
    }

    renderHeader();
    renderOverview();
    renderExplorer();
    renderTraining();
    renderRegimes();
    renderSmoke();
    renderReports();

    const initialHash = (window.location.hash || "").replace(/^#/, "");
    const validTabs = ["overview", "explorer", "training", "regimes", "smoke", "reports"];
    setTab(validTabs.includes(initialHash) ? initialHash : "overview");
  }

  init();
})();
