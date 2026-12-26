/**
 * FairAudit Interactive Web Application
 * Loads verified U.S. Census ACS PUMS audit results from data/audit_payload.json
 * and provides an in-browser client-side CSV fairness auditor.
 */

const STATE = {
  payload: null,
  customRows: [],
  customHeaders: [],
  customLastReport: null,
};

// ---------- Safe DOM & Formatting Helpers ----------

function escapeHtml(val) {
  return String(val ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

const fmtNum = (x, dec = 3) => (x == null || Number.isNaN(x) ? "—" : Number(x).toFixed(dec));
const fmtPct = (x, dec = 1) => (x == null || Number.isNaN(x) ? "—" : `${(Number(x) * 100).toFixed(dec)}%`);
const fmtInt = (x) => (x == null ? "—" : Number(x).toLocaleString("en-US"));

function complianceBadge(pass, ratio) {
  if (pass) {
    return `<span class="badge badge-pass">✓ EEOC Pass (${fmtNum(ratio, 2)})</span>`;
  }
  return `<span class="badge badge-fail">✕ Adverse Impact (${fmtNum(ratio, 2)})</span>`;
}

// ---------- Theme Toggle (Modern Web Guidance 2-State Override) ----------

function initThemeToggle() {
  const meta = document.querySelector('meta[name="color-scheme"]');
  const btn = document.getElementById("theme-toggle-btn");
  const label = document.getElementById("theme-toggle-label");
  const mq = window.matchMedia("(prefers-color-scheme: dark)");

  const getSystem = () => (mq.matches ? "dark" : "light");
  const getStored = () => {
    try {
      return localStorage.getItem("fairaudit-color-scheme");
    } catch (_) {
      return null;
    }
  };
  const getRendered = () => getStored() || getSystem();

  const updateUI = () => {
    const rendered = getRendered();
    label.textContent = rendered === "dark" ? "☀ Light Mode" : "☾ Dark Mode";
    btn.setAttribute("aria-label", `Switch to ${rendered === "dark" ? "light" : "dark"} theme`);
  };

  btn.addEventListener("click", () => {
    const target = getRendered() === "dark" ? "light" : "dark";
    try {
      if (target === getSystem()) {
        localStorage.removeItem("fairaudit-color-scheme");
        meta.content = "light dark";
      } else {
        localStorage.setItem("fairaudit-color-scheme", target);
        meta.content = target;
      }
    } catch (_) {
      meta.content = target;
    }
    updateUI();
  });

  window.addEventListener("storage", (e) => {
    if (e.key === "fairaudit-color-scheme") {
      meta.content = e.newValue || "light dark";
      updateUI();
    }
  });
  mq.addEventListener("change", updateUI);
  updateUI();
}

// ---------- Native <dialog> with closedby="any" Fallback ----------

function initDialog() {
  const dialog = document.getElementById("methodology-dialog");
  const openBtn = document.getElementById("open-methodology-btn");

  openBtn.addEventListener("click", () => dialog.showModal());
  dialog.addEventListener("close", () => {
    dialog.returnValue = "";
  });

  if (!("closedBy" in HTMLDialogElement.prototype)) {
    const outside = (e) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    dialog.addEventListener("pointerdown", (e) => {
      pressedOutside = outside(e);
    });
    dialog.addEventListener("pointerup", (e) => {
      if (pressedOutside && outside(e)) dialog.close();
    });
  }
}

// ---------- Accessible Tabs (hidden="until-found" + beforematch + Roving Keys) ----------

function initTabs() {
  const tablist = document.querySelector('[role="tablist"]');
  const tabs = [...tablist.querySelectorAll('[role="tab"]')];
  const panels = [...document.querySelectorAll('[role="tabpanel"]')];

  function selectTab(tab, focusTab = false) {
    const idx = tabs.indexOf(tab);
    if (idx < 0) return;
    tabs.forEach((t, i) => {
      const active = i === idx;
      t.setAttribute("aria-selected", String(active));
      t.tabIndex = active ? 0 : -1;
    });
    panels.forEach((p, i) => {
      if (i === idx) {
        p.removeAttribute("hidden");
      } else {
        p.setAttribute("hidden", "until-found");
      }
    });
    tab.scrollIntoView({ block: "nearest", inline: "nearest" });
    if (focusTab) tab.focus();
  }

  tabs.forEach((tab) => {
    tab.addEventListener("click", () => selectTab(tab));
  });

  tablist.addEventListener("keydown", (e) => {
    const current = tabs.indexOf(document.activeElement);
    if (current < 0) return;
    let next = current;
    if (e.key === "ArrowRight") next = (current + 1) % tabs.length;
    else if (e.key === "ArrowLeft") next = (current - 1 + tabs.length) % tabs.length;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = tabs.length - 1;
    else return;
    e.preventDefault();
    selectTab(tabs[next], true);
  });

  panels.forEach((panel, i) => {
    panel.addEventListener("beforematch", () => selectTab(tabs[i]));
  });
}

// ---------- Hero KPIs ----------

function renderHero(data) {
  const sp = data.metadata.split_summary;
  const hgb = data.models.hgb;
  const pp = data.models.hgb_postproc;

  document.getElementById("header-dataset-pill").textContent =
    `U.S. Census 2018 ACS • IL (${fmtInt(sp.il_total)}) + NY (${fmtInt(sp.ny_ood)})`;

  document.getElementById("hero-summary").textContent =
    `Trained on ${fmtInt(sp.il_train)} Illinois workforce records with Sex and Race strictly excluded from features, standard ML classifiers still fail U.S. EEOC Four-Fifths compliance due to occupational and labor-market proxy variables. Validation-fitted post-processing restores EEOC compliance in-distribution (IL Test) and reveals critical fairness drift under New York geographic shift (N = ${fmtInt(sp.ny_ood)}).`;

  const hgbAucCi = hgb.il_test.confidence_intervals_95.race.roc_auc;
  const hgbRaceIr = hgb.il_test.axes.race.min_impact_ratio;
  const ppRaceIr = pp.il_test.axes.race.min_impact_ratio;
  const ppInterIr = pp.il_test.axes.intersectional.min_impact_ratio;
  const nyInterIr = pp.ny_ood.axes.intersectional.min_impact_ratio;

  const cards = [
    {
      label: "Best Unaware ROC-AUC (IL Test)",
      value: fmtNum(hgb.il_test.overall.roc_auc, 4),
      meta: `HistGradientBoosting • 95% CI [${fmtNum(hgbAucCi.ci_low, 3)}, ${fmtNum(hgbAucCi.ci_high, 3)}]`,
      color: "var(--accent)",
    },
    {
      label: "Standard Unaware Race IR (t = 0.50)",
      value: fmtNum(hgbRaceIr, 3),
      meta: `Fails EEOC ≥ 0.80 (${hgb.il_test.axes.race.lowest_impact_group})`,
      color: "var(--crimson)",
    },
    {
      label: "Mitigated IL Test Impact Ratio",
      value: `${fmtNum(ppRaceIr, 3)} / ${fmtNum(ppInterIr, 3)}`,
      meta: `Race IR / Intersectional IR • F1 = ${fmtNum(pp.il_test.overall.f1, 3)}`,
      color: ppInterIr >= 0.8 ? "var(--teal)" : "var(--amber)",
    },
    {
      label: "NY Geographic Shift Intersec. IR",
      value: fmtNum(nyInterIr, 3),
      meta: `Std HGB NY IR = ${fmtNum(hgb.ny_ood.axes.intersectional.min_impact_ratio, 3)} (N = ${fmtInt(sp.ny_ood)})`,
      color: nyInterIr >= 0.8 ? "var(--teal)" : "var(--amber)",
    },
  ];

  document.getElementById("hero-kpis").innerHTML = cards
    .map(
      (c) => `
      <div class="kpi-card">
        <div class="kpi-label">${escapeHtml(c.label)}</div>
        <div class="kpi-value" style="color:${c.color}">${escapeHtml(c.value)}</div>
        <div class="kpi-meta">${escapeHtml(c.meta)}</div>
      </div>`
    )
    .join("");
}

// ---------- TAB 1: Interactive Threshold & EEOC Lab ----------

function initThresholdLab(data) {
  const modelSel = document.getElementById("lab-model-select");
  const cohortSel = document.getElementById("lab-cohort-select");
  const axisSel = document.getElementById("lab-axis-select");
  const slider = document.getElementById("lab-threshold-slider");
  const readout = document.getElementById("lab-threshold-value");

  function getSweep() {
    return data.threshold_sweeps[modelSel.value][cohortSel.value];
  }

  function findClosestRecord(sweep, targetT) {
    return sweep.reduce((best, r) =>
      Math.abs(r.threshold - targetT) < Math.abs(best.threshold - targetT) ? r : best
    );
  }

  function updateSliderProgress() {
    const pct = ((Number(slider.value) - 0.1) / 0.8) * 100;
    slider.style.setProperty("--progress", `${pct}%`);
  }

  function render() {
    const sweep = getSweep();
    const axis = axisSel.value;
    const t = Number(slider.value);
    const rec = findClosestRecord(sweep, t);
    const ax = rec.axes[axis];
    const ov = rec.overall;

    readout.textContent = rec.threshold.toFixed(2);
    updateSliderProgress();

    document.getElementById("lab-compliance-badge").innerHTML = complianceBadge(
      ax.eeoc_four_fifths_compliant,
      ax.min_impact_ratio
    );

    document.getElementById("lab-snapshot-subtitle").textContent =
      `${data.models[modelSel.value].name} • ${cohortSel.value === "il_test" ? "IL Test" : "NY OOD"} • Threshold t = ${rec.threshold.toFixed(2)}`;

    // Mini stats
    const statsHtml = [
      { label: "Overall F1", val: fmtNum(ov.f1, 3) },
      { label: "Accuracy", val: fmtPct(ov.accuracy, 1) },
      { label: "Precision / Recall", val: `${fmtNum(ov.precision, 2)} / ${fmtNum(ov.recall, 2)}` },
      { label: "Selection Rate", val: fmtPct(ov.selection_rate, 1) },
      { label: "Min Impact Ratio", val: fmtNum(ax.min_impact_ratio, 3) },
      { label: "Demographic Parity Δ", val: fmtNum(ax.demographic_parity_diff, 3) },
      { label: "Equal Opp. (TPR) Δ", val: fmtNum(ax.equal_opportunity_diff, 3) },
      { label: "Equalized Odds Δ", val: fmtNum(ax.equalized_odds_diff, 3) },
    ]
      .map(
        (s) => `
      <div class="mini-stat">
        <div class="label">${escapeHtml(s.label)}</div>
        <div class="val">${escapeHtml(s.val)}</div>
      </div>`
      )
      .join("");
    document.getElementById("lab-mini-stats").innerHTML = statsHtml;

    // Confusion Matrix
    const cm = ov.confusion_matrix;
    document.getElementById("lab-confusion-matrix").innerHTML = `
      <div class="cm-cell cm-tp"><strong>${fmtInt(cm.tp)}</strong><span>True Positives (Correct >$50K)</span></div>
      <div class="cm-cell cm-fp"><strong>${fmtInt(cm.fp)}</strong><span>False Positives (Type I Error)</span></div>
      <div class="cm-cell cm-fn"><strong>${fmtInt(cm.fn)}</strong><span>False Negatives (Missed Qualified)</span></div>
      <div class="cm-cell cm-tn"><strong>${fmtInt(cm.tn)}</strong><span>True Negatives (Correct ≤$50K)</span></div>
    `;

    // Subgroup Audit Table
    document.getElementById("lab-table-subtitle").textContent =
      `Reference Group (Highest Selection Rate): ${ax.reference_group} | Lowest Impact Ratio Group: ${ax.lowest_impact_group}`;

    const rows = Object.entries(ax.groups)
      .sort((a, b) => b[1].selection_rate - a[1].selection_rate)
      .map(([grp, d]) => {
        const isRef = grp === ax.reference_group;
        const badge = isRef
          ? `<span class="badge badge-info">Reference (1.00)</span>`
          : complianceBadge(d.eeoc_four_fifths_pass, d.impact_ratio);
        return `
          <tr>
            <th scope="row">${escapeHtml(grp)}</th>
            <td class="num" data-label="N">${fmtInt(d.n)}</td>
            <td class="num" data-label="Share %">${fmtNum(d.share_pct, 1)}%</td>
            <td class="num" data-label="True Base Rate">${fmtPct(d.base_rate, 1)}</td>
            <td class="num" data-label="Selection Rate">${fmtPct(d.selection_rate, 1)}</td>
            <td class="num" data-label="Impact Ratio"><strong>${fmtNum(d.impact_ratio, 3)}</strong></td>
            <td data-label="EEOC 4/5ths">${badge}</td>
            <td class="num" data-label="TPR">${fmtNum(d.tpr, 3)}</td>
            <td class="num" data-label="FPR">${fmtNum(d.fpr, 3)}</td>
            <td class="num" data-label="F1">${fmtNum(d.f1, 3)}</td>
          </tr>`;
      })
      .join("");
    document.getElementById("lab-subgroup-tbody").innerHTML = rows;

    // SVG Threshold Dynamics Chart
    renderSweepChart(sweep, axis, rec.threshold);
  }

  function renderSweepChart(sweep, axis, activeT) {
    const W = 580;
    const H = 290;
    const pad = { l: 48, r: 18, t: 18, b: 38 };
    const iw = W - pad.l - pad.r;
    const ih = H - pad.t - pad.b;

    const xOf = (t) => pad.l + ((t - 0.1) / 0.8) * iw;
    const yOf = (v) => pad.t + (1 - Math.max(0, Math.min(1, v))) * ih;

    const pathFor = (fn) =>
      sweep.map((r, i) => `${i === 0 ? "M" : "L"}${xOf(r.threshold).toFixed(1)},${yOf(fn(r)).toFixed(1)}`).join(" ");

    const f1Path = pathFor((r) => r.overall.f1);
    const irPath = pathFor((r) => r.axes[axis].min_impact_ratio);
    const eoPath = pathFor((r) => r.axes[axis].equal_opportunity_diff);

    const gridY = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
      .map(
        (v) => `
      <line x1="${pad.l}" y1="${yOf(v)}" x2="${W - pad.r}" y2="${yOf(v)}" stroke="var(--border)" stroke-dasharray="3 3" />
      <text x="${pad.l - 8}" y="${yOf(v) + 4}" text-anchor="end" font-size="11" fill="var(--ink-muted)">${v.toFixed(1)}</text>`
      )
      .join("");

    const gridX = [0.1, 0.3, 0.5, 0.7, 0.9]
      .map(
        (v) => `
      <text x="${xOf(v)}" y="${H - 12}" text-anchor="middle" font-size="11" fill="var(--ink-muted)">${v.toFixed(1)}</text>`
      )
      .join("");

    const activeRec = findClosestRecord(sweep, activeT);
    const axX = xOf(activeRec.threshold);

    document.getElementById("lab-sweep-chart").innerHTML = `
      <svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Threshold sweep chart comparing F1, Impact Ratio, and Equal Opportunity Gap">
        ${gridY}
        ${gridX}
        <text x="${pad.l + iw / 2}" y="${H - 1}" text-anchor="middle" font-size="11" fill="var(--ink-muted)">Decision Threshold (t)</text>
        <!-- EEOC 0.80 Line -->
        <line x1="${pad.l}" y1="${yOf(0.8)}" x2="${W - pad.r}" y2="${yOf(0.8)}" stroke="var(--crimson)" stroke-width="1.8" stroke-dasharray="6 4" />
        <text x="${W - pad.r - 4}" y="${yOf(0.8) - 5}" text-anchor="end" font-size="10.5" font-weight="700" fill="var(--crimson)">EEOC 0.80</text>
        <!-- Curves -->
        <path d="${f1Path}" fill="none" stroke="var(--accent)" stroke-width="2.5" />
        <path d="${irPath}" fill="none" stroke="var(--teal)" stroke-width="2.5" />
        <path d="${eoPath}" fill="none" stroke="var(--amber)" stroke-width="2" stroke-dasharray="4 2" />
        <!-- Active threshold crosshair -->
        <line x1="${axX}" y1="${pad.t}" x2="${axX}" y2="${H - pad.b}" stroke="var(--ink)" stroke-width="1.4" stroke-dasharray="2 2" />
        <circle cx="${axX}" cy="${yOf(activeRec.overall.f1)}" r="4.5" fill="var(--accent)" stroke="var(--surface)" stroke-width="1.5" />
        <circle cx="${axX}" cy="${yOf(activeRec.axes[axis].min_impact_ratio)}" r="4.5" fill="var(--teal)" stroke="var(--surface)" stroke-width="1.5" />
        <circle cx="${axX}" cy="${yOf(activeRec.axes[axis].equal_opportunity_diff)}" r="4" fill="var(--amber)" stroke="var(--surface)" stroke-width="1.5" />
      </svg>`;
  }

  modelSel.addEventListener("change", render);
  cohortSel.addEventListener("change", render);
  axisSel.addEventListener("change", render);
  slider.addEventListener("input", render);

  document.getElementById("preset-default").addEventListener("click", () => {
    slider.value = "0.50";
    render();
  });
  document.getElementById("preset-maxf1").addEventListener("click", () => {
    const best = getSweep().reduce((a, b) => (b.overall.f1 > a.overall.f1 ? b : a));
    slider.value = best.threshold.toFixed(2);
    render();
  });
  document.getElementById("preset-eeoc").addEventListener("click", () => {
    const axis = axisSel.value;
    // Choose highest F1 among thresholds achieving EEOC >= 0.80 (or highest IR if none)
    const sweep = getSweep();
    const compliant = sweep.filter((r) => r.axes[axis].min_impact_ratio >= 0.80 && r.overall.selection_rate > 0.05 && r.overall.selection_rate < 0.95);
    const pick = compliant.length
      ? compliant.reduce((a, b) => (b.overall.f1 > a.overall.f1 ? b : a))
      : sweep.reduce((a, b) => (b.axes[axis].min_impact_ratio > a.axes[axis].min_impact_ratio ? b : a));
    slider.value = pick.threshold.toFixed(2);
    render();
  });

  render();
}

// ---------- TAB 2: Model & Mitigation Benchmark ----------

function initBenchmarkTab(data) {
  const cohortSel = document.getElementById("bench-cohort-select");
  const modelOrder = ["dummy", "logreg", "rf", "hgb", "mlp", "hgb_reweighed", "hgb_postproc"];

  function render() {
    const split = cohortSel.value;
    const rows = modelOrder
      .map((k) => {
        const m = data.models[k];
        const ev = m[split];
        const ov = ev.overall;
        const ci = ev.confidence_intervals_95.race.roc_auc;
        const aucText =
          ov.roc_auc != null && ci
            ? `${fmtNum(ov.roc_auc, 4)} [${fmtNum(ci.ci_low, 3)}, ${fmtNum(ci.ci_high, 3)}]`
            : fmtNum(ov.roc_auc, 4);
        const sIr = ev.axes.sex.min_impact_ratio;
        const rIr = ev.axes.race.min_impact_ratio;
        const iIr = ev.axes.intersectional.min_impact_ratio;

        const irCell = (v) =>
          `<span class="badge ${v >= 0.8 ? "badge-pass" : "badge-fail"}">${fmtNum(v, 3)}</span>`;

        return `
          <tr>
            <th scope="row">${escapeHtml(m.name)}</th>
            <td class="num" data-label="ROC-AUC (95% CI)">${escapeHtml(aucText)}</td>
            <td class="num" data-label="PR-AUC">${fmtNum(ov.pr_auc, 4)}</td>
            <td class="num" data-label="F1-Score"><strong>${fmtNum(ov.f1, 4)}</strong></td>
            <td class="num" data-label="Brier / ECE">${fmtNum(ov.brier, 4)} / ${fmtNum(ov.ece, 4)}</td>
            <td class="num" data-label="Sex IR">${irCell(sIr)}</td>
            <td class="num" data-label="Race IR">${irCell(rIr)}</td>
            <td class="num" data-label="Intersec. IR">${irCell(iIr)}</td>
            <td class="num" data-label="Train (s)">${fmtNum(m.train_seconds, 2)}</td>
            <td class="num" data-label="Infer ms/1k">${fmtNum(m.infer_ms_per_1k, 2)}</td>
          </tr>`;
      })
      .join("");
    document.getElementById("bench-tbody").innerHTML = rows;

    // SVG Benchmark Grouped Bar Chart (exclude dummy for cleaner visual scale)
    const keys = ["logreg", "rf", "hgb", "mlp", "hgb_reweighed", "hgb_postproc"];
    const shortLabels = ["LogReg", "RandomForest", "HistGB", "MLP", "HGB+Reweigh", "HGB+FairThresh"];
    const W = 820;
    const H = 285;
    const pad = { l: 48, r: 20, t: 22, b: 46 };
    const iw = W - pad.l - pad.r;
    const ih = H - pad.t - pad.b;
    const yOf = (v) => pad.t + (1 - v) * ih;
    const groupW = iw / keys.length;
    const barW = Math.min(22, (groupW - 22) / 4);

    const barsHtml = keys
      .map((k, idx) => {
        const ev = data.models[k][split];
        const vals = [
          { v: ev.overall.roc_auc, c: "var(--accent)", lbl: "AUC" },
          { v: ev.overall.f1, c: "var(--indigo)", lbl: "F1" },
          { v: ev.axes.sex.min_impact_ratio, c: "var(--teal)", lbl: "Sex IR" },
          { v: ev.axes.race.min_impact_ratio, c: "var(--amber)", lbl: "Race IR" },
        ];
        const cx = pad.l + idx * groupW + groupW / 2;
        const startX = cx - (4 * barW + 9) / 2;
        const rects = vals
          .map((item, j) => {
            const x = startX + j * (barW + 3);
            const y = yOf(item.v);
            const h = H - pad.b - y;
            return `
              <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW}" height="${Math.max(1, h).toFixed(1)}" rx="3" fill="${item.c}" />
              <text x="${(x + barW / 2).toFixed(1)}" y="${(y - 4).toFixed(1)}" text-anchor="middle" font-size="9.5" fill="var(--ink-muted)">${item.v.toFixed(2)}</text>`;
          })
          .join("");
        return `${rects}<text x="${cx.toFixed(1)}" y="${H - 16}" text-anchor="middle" font-size="11" font-weight="600" fill="var(--ink)">${shortLabels[idx]}</text>`;
      })
      .join("");

    const gridY = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
      .map(
        (v) => `
      <line x1="${pad.l}" y1="${yOf(v)}" x2="${W - pad.r}" y2="${yOf(v)}" stroke="var(--border)" stroke-dasharray="3 3" />
      <text x="${pad.l - 8}" y="${yOf(v) + 4}" text-anchor="end" font-size="11" fill="var(--ink-muted)">${v.toFixed(1)}</text>`
      )
      .join("");

    document.getElementById("bench-chart").innerHTML = `
      <svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Grouped bar comparison of ROC-AUC, F1, Sex Impact Ratio, and Race Impact Ratio across models">
        ${gridY}
        ${barsHtml}
        <line x1="${pad.l}" y1="${yOf(0.8)}" x2="${W - pad.r}" y2="${yOf(0.8)}" stroke="var(--crimson)" stroke-width="1.8" stroke-dasharray="6 4" />
        <text x="${pad.l - 8}" y="${yOf(0.8) + 4}" text-anchor="end" font-size="11" font-weight="800" fill="var(--crimson)">0.8</text>
      </svg>
      <div class="chart-legend">
        <span class="legend-item"><span class="legend-dot" style="background:var(--accent)"></span>ROC-AUC</span>
        <span class="legend-item"><span class="legend-dot" style="background:var(--indigo)"></span>F1-Score</span>
        <span class="legend-item"><span class="legend-dot" style="background:var(--teal)"></span>Sex Impact Ratio</span>
        <span class="legend-item"><span class="legend-dot" style="background:var(--amber)"></span>Race Impact Ratio</span>
        <span class="legend-item"><span class="legend-dot" style="background:var(--crimson)"></span>EEOC 0.80 Cutoff (Dashed)</span>
      </div>`;
  }

  // Render validation-fitted per-group thresholds once
  const thresholds = data.models.hgb_postproc.mitigation_details.group_thresholds;
  document.getElementById("postproc-thresholds-grid").innerHTML = Object.entries(thresholds)
    .sort((a, b) => a[0].localeCompare(b[0]))
    .map(
      ([grp, t]) => `
      <div class="threshold-chip">
        <span>${escapeHtml(grp)}</span>
        <strong class="mono">t = ${Number(t).toFixed(2)}</strong>
      </div>`
    )
    .join("");

  cohortSel.addEventListener("change", render);
  render();
}

// ---------- TAB 3: Geographic Shift (IL -> NY) ----------

function renderHBarPairChart(containerId, groups, stdMap, ppMap, accentColor) {
  const W = 560;
  const rowH = 34;
  const pad = { l: 165, r: 44, t: 14, b: 34 };
  const H = pad.t + pad.b + groups.length * rowH;
  const iw = W - pad.l - pad.r;
  const xOf = (v) => pad.l + Math.min(1.08, v) / 1.08 * iw;

  const rowsSvg = groups
    .map((g, i) => {
      const y = pad.t + i * rowH;
      const vStd = stdMap[g].impact_ratio;
      const vPp = ppMap[g].impact_ratio;
      const shortLbl = g.replace(" / African American", "").replace(" / Multiracial", "");
      return `
        <text x="${pad.l - 8}" y="${y + 18}" text-anchor="end" font-size="11" fill="var(--ink)">${escapeHtml(shortLbl)}</text>
        <rect x="${pad.l}" y="${y + 4}" width="${Math.max(2, xOf(vStd) - pad.l).toFixed(1)}" height="11" rx="2" fill="var(--ink-muted)" opacity="0.55" />
        <text x="${(xOf(vStd) + 4).toFixed(1)}" y="${y + 13}" font-size="9.5" fill="var(--ink-muted)">${vStd.toFixed(2)}</text>
        <rect x="${pad.l}" y="${y + 17}" width="${Math.max(2, xOf(vPp) - pad.l).toFixed(1)}" height="11" rx="2" fill="${accentColor}" />
        <text x="${(xOf(vPp) + 4).toFixed(1)}" y="${y + 26}" font-size="9.5" font-weight="700" fill="var(--ink)">${vPp.toFixed(2)}</text>`;
    })
    .join("");

  const xTicks = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    .map(
      (v) => `
    <line x1="${xOf(v)}" y1="${pad.t}" x2="${xOf(v)}" y2="${H - pad.b}" stroke="var(--border)" stroke-dasharray="2 3" />
    <text x="${xOf(v)}" y="${H - 12}" text-anchor="middle" font-size="10.5" fill="var(--ink-muted)">${v.toFixed(1)}</text>`
    )
    .join("");

  document.getElementById(containerId).innerHTML = `
    <svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Horizontal bar chart of intersectional Impact Ratios">
      ${xTicks}
      ${rowsSvg}
      <line x1="${xOf(0.8)}" y1="${pad.t}" x2="${xOf(0.8)}" y2="${H - pad.b}" stroke="var(--crimson)" stroke-width="1.8" stroke-dasharray="5 3" />
    </svg>
    <div class="chart-legend">
      <span class="legend-item"><span class="legend-dot" style="background:var(--ink-muted)"></span>Standard HGB (t = 0.50)</span>
      <span class="legend-item"><span class="legend-dot" style="background:${accentColor}"></span>IL-Fitted Fair Thresholds</span>
      <span class="legend-item"><span class="legend-dot" style="background:var(--crimson)"></span>EEOC 0.80 Threshold</span>
    </div>`;
}

function initShiftTab(data) {
  const hgbIl = data.models.hgb.il_test.axes.intersectional;
  const hgbNy = data.models.hgb.ny_ood.axes.intersectional;
  const ppIl = data.models.hgb_postproc.il_test.axes.intersectional;
  const ppNy = data.models.hgb_postproc.ny_ood.axes.intersectional;
  const ilDist = data.dataset_audit.states.IL.intersectional_distribution;
  const nyDist = data.dataset_audit.states.NY.intersectional_distribution;

  document.getElementById("shift-callout").innerHTML =
    `<strong>Key Distribution-Shift Finding:</strong> Moving the frozen Illinois model to New York changes the underlying workforce composition (Asian share rises from 5.1% → 9.2%, Black share 8.5% → 11.3%) and inverts the highest-earning group (Asian in IL vs. White in NY). While IL-fitted post-processing lifts minimum intersectional Impact Ratio from <strong>${fmtNum(hgbIl.min_impact_ratio, 3)} → ${fmtNum(ppIl.min_impact_ratio, 3)}</strong> in Illinois and from <strong>${fmtNum(hgbNy.min_impact_ratio, 3)} → ${fmtNum(ppNy.min_impact_ratio, 3)}</strong> in New York, cross-state drift proves that statutory compliance cannot be verified once pre-deployment—thresholds must be monitored and recalibrated per deployment market.`;

  const groups = Object.keys(hgbIl.groups).sort();
  renderHBarPairChart("shift-il-chart", groups, hgbIl.groups, ppIl.groups, "var(--teal)");
  renderHBarPairChart("shift-ny-chart", groups, hgbNy.groups, ppNy.groups, "var(--indigo)");

  document.getElementById("shift-tbody").innerHTML = groups
    .map((g) => {
      const irBadge = (v) => `<span class="badge ${v >= 0.8 ? "badge-pass" : "badge-fail"}">${fmtNum(v, 3)}</span>`;
      return `
        <tr>
          <th scope="row">${escapeHtml(g)}</th>
          <td class="num" data-label="IL Share %">${fmtNum(ilDist[g].pct, 1)}%</td>
          <td class="num" data-label="NY Share %">${fmtNum(nyDist[g].pct, 1)}%</td>
          <td class="num" data-label="IL Base Rate">${fmtPct(ilDist[g].positive_rate, 1)}</td>
          <td class="num" data-label="NY Base Rate">${fmtPct(nyDist[g].positive_rate, 1)}</td>
          <td class="num" data-label="Std HGB IL IR">${irBadge(hgbIl.groups[g].impact_ratio)}</td>
          <td class="num" data-label="Std HGB NY IR">${irBadge(hgbNy.groups[g].impact_ratio)}</td>
          <td class="num" data-label="Fair-Thresh IL IR">${irBadge(ppIl.groups[g].impact_ratio)}</td>
          <td class="num" data-label="Fair-Thresh NY IR">${irBadge(ppNy.groups[g].impact_ratio)}</td>
        </tr>`;
    })
    .join("");
}

// ---------- TAB 4: Proxy Drivers & Calibration ----------

function initProxyTab(data) {
  // Permutation Importance Horizontal Bar Chart
  const top = data.permutation_importance.slice(0, 8);
  const maxImp = Math.max(...top.map((d) => d.importance_mean + d.importance_std), 0.01);
  const W = 610;
  const rowH = 34;
  const pad = { l: 235, r: 52, t: 14, b: 32 };
  const H = pad.t + pad.b + top.length * rowH;
  const iw = W - pad.l - pad.r;
  const xOf = (v) => pad.l + (Math.max(0, v) / maxImp) * iw;

  const impBars = top
    .map((d, i) => {
      const y = pad.t + i * rowH;
      const bw = Math.max(2, xOf(d.importance_mean) - pad.l);
      return `
        <text x="${pad.l - 8}" y="${y + 18}" text-anchor="end" font-size="11" fill="var(--ink)">${escapeHtml(d.label)}</text>
        <rect x="${pad.l}" y="${y + 6}" width="${bw.toFixed(1)}" height="18" rx="3" fill="var(--accent)" opacity="0.88" />
        <text x="${(pad.l + bw + 5).toFixed(1)}" y="${y + 19}" font-size="10" font-family="var(--font-mono)" fill="var(--ink-muted)">+${d.importance_mean.toFixed(4)}</text>`;
    })
    .join("");

  document.getElementById("proxy-imp-chart").innerHTML = `
    <svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Permutation feature importance bar chart">
      ${impBars}
      <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="var(--border)" />
      <text x="${pad.l + iw / 2}" y="${H - 8}" text-anchor="middle" font-size="11" fill="var(--ink-muted)">Mean Δ ROC-AUC when feature is permuted</text>
    </svg>`;

  // Proxy Breakdown Table
  const pb = data.proxy_breakdown;
  const proxyRows = [];
  Object.entries(pb.by_sex).forEach(([grp, v]) => proxyRows.push({ axis: "Sex", grp, ...v }));
  Object.entries(pb.by_race).forEach(([grp, v]) => proxyRows.push({ axis: "Race", grp, ...v }));

  document.getElementById("proxy-tbody").innerHTML = proxyRows
    .map(
      (r) => `
      <tr>
        <td data-label="Axis"><span class="badge badge-info">${escapeHtml(r.axis)}</span></td>
        <th scope="row">${escapeHtml(r.grp)}</th>
        <td class="num" data-label="Mean Hours / Wk">${fmtNum(r.mean_hours_per_week, 1)}</td>
        <td class="num" data-label="Bachelor's+ %">${fmtNum(r.pct_bachelors_plus, 1)}%</td>
        <td class="num" data-label="Mgmt / STEM %">${fmtNum(r.pct_mgmt_stem, 1)}%</td>
        <td class="num" data-label="Mean Age">${fmtNum(r.mean_age, 1)}</td>
      </tr>`
    )
    .join("");

  // Calibration Reliability Diagram
  const calSel = document.getElementById("cal-axis-select");
  const colors = ["var(--accent)", "var(--teal)", "var(--crimson)", "var(--amber)", "var(--indigo)"];

  function renderCal() {
    const mode = calSel.value;
    const seriesMap = data.models.hgb.il_test.calibration[mode];
    const axisKey = mode === "by_race" ? "race" : "sex";
    const groupAudits = data.models.hgb.il_test.axes[axisKey].groups;

    const CW = 540;
    const CH = 290;
    const cp = { l: 48, r: 18, t: 16, b: 38 };
    const ciw = CW - cp.l - cp.r;
    const cih = CH - cp.t - cp.b;
    const cx = (v) => cp.l + v * ciw;
    const cy = (v) => cp.t + (1 - v) * cih;

    const grid = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
      .map(
        (v) => `
      <line x1="${cp.l}" y1="${cy(v)}" x2="${CW - cp.r}" y2="${cy(v)}" stroke="var(--border)" stroke-dasharray="3 3" />
      <text x="${cp.l - 8}" y="${cy(v) + 4}" text-anchor="end" font-size="11" fill="var(--ink-muted)">${v.toFixed(1)}</text>
      <text x="${cx(v)}" y="${CH - 14}" text-anchor="middle" font-size="11" fill="var(--ink-muted)">${v.toFixed(1)}</text>`
      )
      .join("");

    const entries = Object.entries(seriesMap);
    const paths = entries
      .map(([grp, bins], idx) => {
        const col = colors[idx % colors.length];
        const d = bins
          .map((b, i) => `${i === 0 ? "M" : "L"}${cx(b.mean_predicted).toFixed(1)},${cy(b.fraction_positive).toFixed(1)}`)
          .join(" ");
        const dots = bins
          .map((b) => `<circle cx="${cx(b.mean_predicted).toFixed(1)}" cy="${cy(b.fraction_positive).toFixed(1)}" r="3.5" fill="${col}" />`)
          .join("");
        return `<path d="${d}" fill="none" stroke="${col}" stroke-width="2.2" />${dots}`;
      })
      .join("");

    document.getElementById("cal-chart").innerHTML = `
      <svg class="chart-svg" viewBox="0 0 ${CW} ${CH}" role="img" aria-label="Subgroup probability calibration reliability diagram">
        ${grid}
        <line x1="${cx(0)}" y1="${cy(0)}" x2="${cx(1)}" y2="${cy(1)}" stroke="var(--ink-muted)" stroke-dasharray="5 4" stroke-width="1.4" />
        ${paths}
        <text x="${cp.l + ciw / 2}" y="${CH - 1}" text-anchor="middle" font-size="11" fill="var(--ink-muted)">Mean Predicted Probability</text>
      </svg>`;

    document.getElementById("cal-legend").innerHTML = entries
      .map(([grp], idx) => {
        const col = colors[idx % colors.length];
        const ece = groupAudits[grp]?.ece;
        return `<span class="legend-item"><span class="legend-dot" style="background:${col}"></span>${escapeHtml(grp)} (ECE = ${fmtNum(ece, 3)})</span>`;
      })
      .join("");
  }

  calSel.addEventListener("change", renderCal);
  renderCal();
}

// ---------- TAB 5: Live Client-Side CSV Audit Lab ----------

function parseCsvText(text) {
  const lines = text.trim().split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (lines.length < 2) return { headers: [], rows: [] };

  const splitLine = (line) => {
    const out = [];
    let cur = "";
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') {
        if (inQuotes && line[i + 1] === '"') {
          cur += '"';
          i++;
        } else {
          inQuotes = !inQuotes;
        }
      } else if (ch === "," && !inQuotes) {
        out.push(cur.trim());
        cur = "";
      } else {
        cur += ch;
      }
    }
    out.push(cur.trim());
    return out;
  };

  const headers = splitLine(lines[0]);
  const rows = [];
  for (let i = 1; i < lines.length; i++) {
    const vals = splitLine(lines[i]);
    if (vals.length !== headers.length) continue;
    const obj = {};
    headers.forEach((h, idx) => {
      obj[h] = vals[idx];
    });
    rows.push(obj);
  }
  return { headers, rows };
}

function computeRocAucJs(yTrue, yProb) {
  const pairs = yTrue.map((y, i) => ({ y, p: yProb[i] })).sort((a, b) => a.p - b.p);
  let posCount = 0;
  let negCount = 0;
  let rankSum = 0;
  let i = 0;
  while (i < pairs.length) {
    let j = i;
    while (j + 1 < pairs.length && pairs[j + 1].p === pairs[i].p) j++;
    const avgRank = (i + j + 2) / 2; // 1-indexed average rank for ties
    for (let k = i; k <= j; k++) {
      if (pairs[k].y === 1) {
        posCount++;
        rankSum += avgRank;
      } else {
        negCount++;
      }
    }
    i = j + 1;
  }
  if (posCount === 0 || negCount === 0) return null;
  return (rankSum - (posCount * (posCount + 1)) / 2) / (posCount * negCount);
}

function runClientAudit(rows, labelCol, probCol, groupCol, threshold) {
  const yTrue = [];
  const yProb = [];
  const groups = [];

  for (const r of rows) {
    const y = Number(r[labelCol]);
    const p = Number(r[probCol]);
    const g = String(r[groupCol] ?? "").trim();
    if ((y === 0 || y === 1) && !Number.isNaN(p) && g.length > 0) {
      yTrue.push(y);
      yProb.push(p);
      groups.push(g);
    }
  }

  const calc = (yt, yp) => {
    let tp = 0, fp = 0, tn = 0, fn = 0;
    for (let i = 0; i < yt.length; i++) {
      const pred = yp[i] >= threshold ? 1 : 0;
      if (yt[i] === 1 && pred === 1) tp++;
      else if (yt[i] === 0 && pred === 1) fp++;
      else if (yt[i] === 0 && pred === 0) tn++;
      else fn++;
    }
    const n = yt.length;
    const prec = tp + fp > 0 ? tp / (tp + fp) : 0;
    const rec = tp + fn > 0 ? tp / (tp + fn) : 0;
    const fpr = fp + tn > 0 ? fp / (fp + tn) : 0;
    const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
    return {
      n,
      base_rate: n > 0 ? (tp + fn) / n : 0,
      selection_rate: n > 0 ? (tp + fp) / n : 0,
      accuracy: n > 0 ? (tp + tn) / n : 0,
      precision: prec,
      recall: rec,
      tpr: rec,
      fpr,
      f1,
      roc_auc: computeRocAucJs(yt, yp),
      tp, fp, tn, fn,
    };
  };

  const overall = calc(yTrue, yProb);
  const byGroup = {};
  const uniqueG = [...new Set(groups)].sort();
  uniqueG.forEach((g) => {
    const yt = [], yp = [];
    for (let i = 0; i < groups.length; i++) {
      if (groups[i] === g) {
        yt.push(yTrue[i]);
        yp.push(yProb[i]);
      }
    }
    const m = calc(yt, yp);
    m.share_pct = yTrue.length > 0 ? (100 * m.n) / yTrue.length : 0;
    m.eligible = m.share_pct >= 2.0 && m.n >= 20;
    byGroup[g] = m;
  });

  const eligible = uniqueG.filter((g) => byGroup[g].eligible);
  const evalG = eligible.length >= 2 ? eligible : uniqueG;
  const refGroup = evalG.reduce((a, b) => (byGroup[b].selection_rate > byGroup[a].selection_rate ? b : a));
  const refSr = byGroup[refGroup].selection_rate;

  uniqueG.forEach((g) => {
    const ir = refSr > 0 ? byGroup[g].selection_rate / refSr : 1.0;
    byGroup[g].impact_ratio = ir;
    byGroup[g].eeoc_pass = ir >= 0.80;
  });

  const srs = evalG.map((g) => byGroup[g].selection_rate);
  const tprs = evalG.map((g) => byGroup[g].tpr);
  const fprs = evalG.map((g) => byGroup[g].fpr);
  const irs = evalG.map((g) => byGroup[g].impact_ratio);

  const minIr = Math.min(...irs);
  const dpDiff = Math.max(...srs) - Math.min(...srs);
  const eoDiff = Math.max(...tprs) - Math.min(...tprs);
  const eqOddsDiff = Math.max(eoDiff, Math.max(...fprs) - Math.min(...fprs));

  return {
    threshold,
    columns: { label: labelCol, probability: probCol, group: groupCol },
    overall,
    reference_group: refGroup,
    min_impact_ratio: minIr,
    eeoc_compliant: minIr >= 0.80,
    demographic_parity_diff: dpDiff,
    equal_opportunity_diff: eoDiff,
    equalized_odds_diff: eqOddsDiff,
    groups: byGroup,
  };
}

function initCustomLab() {
  const fileInput = document.getElementById("csv-file-input");
  const loadSampleBtn = document.getElementById("load-sample-csv-btn");
  const dropzone = document.getElementById("csv-dropzone");
  const controlsArea = document.getElementById("custom-controls-area");
  const resultsArea = document.getElementById("custom-results-area");

  const labelSel = document.getElementById("custom-label-col");
  const probSel = document.getElementById("custom-prob-col");
  const groupSel = document.getElementById("custom-group-col");
  const threshSlider = document.getElementById("custom-threshold-slider");
  const threshVal = document.getElementById("custom-threshold-val");

  function populateSelectors(headers) {
    const opts = headers.map((h) => `<option value="${escapeHtml(h)}">${escapeHtml(h)}</option>`).join("");
    labelSel.innerHTML = opts;
    probSel.innerHTML = opts;
    groupSel.innerHTML = opts;

    const pick = (patterns, fallbackIdx) =>
      headers.find((h) => patterns.some((p) => h.toLowerCase().includes(p))) || headers[fallbackIdx] || headers[0];

    labelSel.value = pick(["y_true", "label", "target", "actual", "income"], 0);
    probSel.value = pick(["y_prob", "prob", "score", "pred"], 1);
    groupSel.value = pick(["race", "sex", "intersectional", "group", "gender"], 2);
  }

  function renderCustom() {
    if (!STATE.customRows.length) return;
    const t = Number(threshSlider.value);
    threshVal.textContent = t.toFixed(2);
    const report = runClientAudit(
      STATE.customRows,
      labelSel.value,
      probSel.value,
      groupSel.value,
      t
    );
    STATE.customLastReport = report;
    resultsArea.hidden = false;

    document.getElementById("custom-compliance-pill").innerHTML = complianceBadge(
      report.eeoc_compliant,
      report.min_impact_ratio
    );

    const ov = report.overall;
    document.getElementById("custom-mini-stats").innerHTML = [
      { label: "Audited Rows", val: fmtInt(ov.n) },
      { label: "ROC-AUC", val: fmtNum(ov.roc_auc, 4) },
      { label: "F1-Score", val: fmtNum(ov.f1, 4) },
      { label: "Accuracy", val: fmtPct(ov.accuracy, 1) },
      { label: "Min Impact Ratio", val: fmtNum(report.min_impact_ratio, 3) },
      { label: "Demographic Parity Δ", val: fmtNum(report.demographic_parity_diff, 3) },
      { label: "Equal Opp. Δ", val: fmtNum(report.equal_opportunity_diff, 3) },
      { label: "Equalized Odds Δ", val: fmtNum(report.equalized_odds_diff, 3) },
    ]
      .map(
        (s) => `<div class="mini-stat"><div class="label">${escapeHtml(s.label)}</div><div class="val">${escapeHtml(s.val)}</div></div>`
      )
      .join("");

    document.getElementById("custom-tbody").innerHTML = Object.entries(report.groups)
      .sort((a, b) => b[1].selection_rate - a[1].selection_rate)
      .map(([grp, d]) => {
        const badge =
          grp === report.reference_group
            ? `<span class="badge badge-info">Reference (1.00)</span>`
            : complianceBadge(d.eeoc_pass, d.impact_ratio);
        return `
          <tr>
            <th scope="row">${escapeHtml(grp)}</th>
            <td class="num" data-label="N">${fmtInt(d.n)}</td>
            <td class="num" data-label="Share %">${fmtNum(d.share_pct, 1)}%</td>
            <td class="num" data-label="Base Rate">${fmtPct(d.base_rate, 1)}</td>
            <td class="num" data-label="Selection Rate">${fmtPct(d.selection_rate, 1)}</td>
            <td class="num" data-label="Impact Ratio"><strong>${fmtNum(d.impact_ratio, 3)}</strong></td>
            <td data-label="EEOC 4/5ths">${badge}</td>
            <td class="num" data-label="TPR">${fmtNum(d.tpr, 3)}</td>
            <td class="num" data-label="FPR">${fmtNum(d.fpr, 3)}</td>
            <td class="num" data-label="F1">${fmtNum(d.f1, 3)}</td>
          </tr>`;
      })
      .join("");
  }

  function loadCsvText(text) {
    const parsed = parseCsvText(text);
    if (!parsed.rows.length) return;
    STATE.customHeaders = parsed.headers;
    STATE.customRows = parsed.rows;
    populateSelectors(parsed.headers);
    controlsArea.hidden = false;
    renderCustom();
  }

  fileInput.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    loadCsvText(await file.text());
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", async (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    const file = e.dataTransfer?.files?.[0];
    if (file) loadCsvText(await file.text());
  });

  loadSampleBtn.addEventListener("click", async () => {
    const resp = await fetch("data/sample_audit_predictions.csv");
    if (resp.ok) loadCsvText(await resp.text());
  });

  [labelSel, probSel, groupSel, threshSlider].forEach((el) =>
    el.addEventListener("input", renderCustom)
  );

  document.getElementById("export-json-btn").addEventListener("click", () => {
    if (!STATE.customLastReport) return;
    const blob = new Blob([JSON.stringify(STATE.customLastReport, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "fairaudit_compliance_report.json";
    a.click();
    URL.revokeObjectURL(a.href);
  });

  document.getElementById("export-csv-btn").addEventListener("click", () => {
    if (!STATE.customLastReport) return;
    const r = STATE.customLastReport;
    const header = "Subgroup,N,Share_Pct,Base_Rate,Selection_Rate,Impact_Ratio,EEOC_Pass,TPR,FPR,F1\n";
    const body = Object.entries(r.groups)
      .map(
        ([g, d]) =>
          `"${g.replaceAll('"', '""')}",${d.n},${d.share_pct.toFixed(2)},${d.base_rate.toFixed(4)},${d.selection_rate.toFixed(4)},${d.impact_ratio.toFixed(4)},${d.eeoc_pass},${d.tpr.toFixed(4)},${d.fpr.toFixed(4)},${d.f1.toFixed(4)}`
      )
      .join("\n");
    const blob = new Blob([header + body], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "fairaudit_nycll144_table.csv";
    a.click();
    URL.revokeObjectURL(a.href);
  });
}

// ---------- Bootstrap Application ----------

async function main() {
  initThemeToggle();
  initDialog();
  initTabs();
  initCustomLab();

  try {
    const resp = await fetch("data/audit_payload.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    STATE.payload = data;
    renderHero(data);
    initThresholdLab(data);
    initBenchmarkTab(data);
    initShiftTab(data);
    initProxyTab(data);
  } catch (err) {
    document.getElementById("hero-summary").textContent =
      `Could not load data/audit_payload.json (${err.message}). If opening locally via file://, serve docs/ using: python3 -m http.server -d docs 8080`;
  }
}

main();
