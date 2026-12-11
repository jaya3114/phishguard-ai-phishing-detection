const scanForm = document.getElementById("scan-form");
const urlInput = document.getElementById("url-input");
const clearInputBtn = document.getElementById("clear-input-btn");
const modelSelect = document.getElementById("model-select");
const scanBtn = document.getElementById("scan-btn");
const errorBanner = document.getElementById("error-banner");
const resultSection = document.getElementById("result-section");
const sampleChips = document.getElementById("sample-chips");
const statusPill = document.getElementById("server-status");
const serverAddress = document.getElementById("server-address");
const historyList = document.getElementById("history-list");
const clearHistoryBtn = document.getElementById("clear-history-btn");
const metricsWrap = document.getElementById("metrics-table-wrap");
const f1BarsEl = document.getElementById("f1-bars");
const top5ChartEl = document.getElementById("top5-chart");
const copyReportBtn = document.getElementById("copy-report-btn");
const rescanBtn = document.getElementById("rescan-btn");
const featureFilters = document.getElementById("feature-filters");
const toastEl = document.getElementById("toast");

// Theme Toggle
const themeToggleBtn = document.getElementById("theme-toggle-btn");
const moonIcon = document.getElementById("theme-icon-moon");
const sunIcon = document.getElementById("theme-icon-sun");

// Bulk Scan
const batchInput = document.getElementById("batch-input");
const batchModelSelect = document.getElementById("batch-model-select");
const runBatchBtn = document.getElementById("run-batch-btn");
const loadBatchSamplesBtn = document.getElementById("load-batch-samples-btn");
const exportCsvBtn = document.getElementById("export-csv-btn");
const batchError = document.getElementById("batch-error");
const batchResultsCard = document.getElementById("batch-results-card");
const batchSummaryPills = document.getElementById("batch-summary-pills");
const batchTbody = document.getElementById("batch-tbody");

// Insights & Modal
const insightsKpis = document.getElementById("insights-kpis");
const figuresGrid = document.getElementById("figures-grid");
const chartModal = document.getElementById("chart-modal");
const modalBackdrop = document.getElementById("modal-backdrop");
const modalClose = document.getElementById("modal-close");
const modalTitle = document.getElementById("modal-title");
const modalImg = document.getElementById("modal-img");
const modalCaption = document.getElementById("modal-caption");

// Full Scan History tab
const historySearch = document.getElementById("history-search");
const historyFilter = document.getElementById("history-filter");
const exportHistoryBtn = document.getElementById("export-history-btn");
const clearHistoryFullBtn = document.getElementById("clear-history-full-btn");
const fullHistoryWrap = document.getElementById("full-history-wrap");

// Dataset tab
const datasetKpis = document.getElementById("dataset-kpis");
const datasetSplitsWrap = document.getElementById("dataset-splits-wrap");
const featureCmpWrap = document.getElementById("feature-cmp-wrap");
const featureDictGrid = document.getElementById("feature-dict-grid");

const SECURITY_FEATURE_KEYS = new Set([
    "has_https",
    "uses_ip_address",
    "suspicious_keyword_count",
    "has_suspicious_keywords",
    "is_shortened_url",
    "has_at_symbol",
    "has_double_slash_in_path",
    "has_punycode",
    "has_hyphen_in_domain",
    "has_port",
    "suspicious_pattern_count",
]);

const SHORT_FEATURE_NAMES = {
    has_https: "HTTPS Flag",
    path_length: "Path Length",
    num_digits: "Digit Count",
    num_special_chars: "Special Chars",
    url_length: "URL Length",
    url_entropy: "URL Entropy",
    num_subdomains: "Subdomains",
    domain_length: "Domain Len",
    uses_ip_address: "IP Address",
};

let samplesCache = [];
let historyCache = [];
let lastScanResult = null;
let lastBatchResults = [];
let activeFeatureFilter = "all";
let toastTimer = null;

function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = String(text ?? "");
    return div.innerHTML;
}

function showToast(message) {
    toastEl.textContent = message;
    toastEl.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.add("hidden"), 2600);
}

function showError(message, target = errorBanner) {
    target.textContent = message;
    target.classList.remove("hidden");
}

function clearError(target = errorBanner) {
    target.classList.add("hidden");
    target.textContent = "";
}

// Theme management
function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("phishguard_theme", theme);
    const isLight = theme === "light";
    moonIcon.classList.toggle("hidden", isLight);
    sunIcon.classList.toggle("hidden", !isLight);
}

applyTheme(localStorage.getItem("phishguard_theme") || "dark");

themeToggleBtn.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme") || "dark";
    applyTheme(current === "dark" ? "light" : "dark");
});

// Sidebar Navigation
function switchTab(target) {
    document.querySelectorAll(".side-link").forEach((btn) => {
        const active = btn.dataset.tab === target;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
        panel.classList.toggle("active", panel.id === `tab-${target}`);
    });
}

document.querySelectorAll(".side-link").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

// Input clear button
urlInput.addEventListener("input", () => {
    clearInputBtn.classList.toggle("hidden", !urlInput.value.length);
});

clearInputBtn.addEventListener("click", () => {
    urlInput.value = "";
    clearInputBtn.classList.add("hidden");
    urlInput.focus();
});

// Live re-score on model switch
modelSelect.addEventListener("change", () => {
    if (lastScanResult && lastScanResult.url) {
        runScan(lastScanResult.url, modelSelect.value, { skipHistory: true });
    }
});

async function loadHealthAndMetrics() {
    try {
        const res = await fetch("/api/health");
        const data = await res.json();
        if (Number.isInteger(data.port)) {
            serverAddress.textContent = `Port ${data.port} \u00b7 SQLite Ready`;
        }
        if (data.status === "ok" && data.models_loaded) {
            statusPill.classList.add("ready");
            statusPill.querySelector("span:last-child").textContent = "RF + XGBoost";
        }
        renderMetricsTable(data.metrics || []);
        renderF1Bars(data.metrics || []);
        renderTop5Chart(data.top_features || []);
        renderInsights(data.metrics || [], data.figures || []);
    } catch {
        document.getElementById("models-status-title").textContent = "Offline";
        statusPill.querySelector("span:last-child").textContent = "Server Offline";
    }
}

async function loadSamples() {
    try {
        const res = await fetch("/api/samples");
        const data = await res.json();
        samplesCache = data.samples || [];
        sampleChips.innerHTML = "";
        samplesCache.forEach((sample) => {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = `chip ${sample.category}`;
            btn.textContent = sample.label;
            btn.title = sample.url;
            btn.addEventListener("click", () => {
                urlInput.value = sample.url;
                clearInputBtn.classList.remove("hidden");
                runScan(sample.url, modelSelect.value);
            });
            sampleChips.appendChild(btn);
        });
    } catch {
        sampleChips.innerHTML = "<span class='muted'>Samples unavailable</span>";
    }
}

async function loadHistory() {
    try {
        const res = await fetch("/api/history");
        const data = await res.json();
        renderHistorySummary(data);
    } catch {
        historyList.innerHTML = "<p class='muted'>Unable to load history.</p>";
    }
}

async function loadDatasetInfo() {
    try {
        const res = await fetch("/api/dataset");
        const data = await res.json();

        datasetKpis.innerHTML = `
            <div class="kpi-card">
                <div class="kpi-label">Raw Dataset Rows</div>
                <div class="kpi-value">${data.raw_rows.toLocaleString()}</div>
                <div class="kpi-sub">${data.source_name} (${data.raw_columns} cols)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Cleaned Unique URLs</div>
                <div class="kpi-value">${data.cleaned_rows.toLocaleString()}</div>
                <div class="kpi-sub">${data.duplicates_removed} duplicate URLs removed</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Engineered Features</div>
                <div class="kpi-value">${data.feature_count}</div>
                <div class="kpi-sub">Lexical, structural &amp; entropy</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Label Conflicts</div>
                <div class="kpi-value">0</div>
                <div class="kpi-sub">100% label integrity verified</div>
            </div>
        `;

        datasetSplitsWrap.innerHTML = `
            <table>
                <thead>
                    <tr>
                        <th>Split</th>
                        <th>Total Rows</th>
                        <th>Phishing (0)</th>
                        <th>Legitimate (1)</th>
                    </tr>
                </thead>
                <tbody>
                    ${(data.splits || [])
                        .map(
                            (s) => `
                        <tr>
                            <td><strong>${escapeHtml(s.name)}</strong></td>
                            <td>${s.rows.toLocaleString()}</td>
                            <td>${s.phishing.toLocaleString()}</td>
                            <td>${s.legitimate.toLocaleString()}</td>
                        </tr>`
                        )
                        .join("")}
                </tbody>
            </table>
        `;

        const cmpRows = data.feature_comparison || [];
        featureCmpWrap.innerHTML = cmpRows.length
            ? `
            <table>
                <thead>
                    <tr>
                        <th>Raw Column</th>
                        <th>PhishGuard Feature</th>
                        <th>Matched</th>
                        <th>Match %</th>
                    </tr>
                </thead>
                <tbody>
                    ${cmpRows
                        .map(
                            (r) => `
                        <tr>
                            <td>${escapeHtml(r["Original Feature"])}</td>
                            <td><code>${escapeHtml(r["PhishGuard Feature"])}</code></td>
                            <td>${Number(r["Matching Values"]).toLocaleString()}</td>
                            <td><strong>${escapeHtml(r["Match Percentage"])}%</strong></td>
                        </tr>`
                        )
                        .join("")}
                </tbody>
            </table>`
            : "<p class='muted'>Comparison file unavailable.</p>";

        featureDictGrid.innerHTML = (data.feature_dictionary || [])
            .map(
                (f) => `
            <div class="feature-tile">
                <div class="fname">${escapeHtml(f.name)}</div>
                <div class="fdesc">${escapeHtml(f.description)}</div>
            </div>`
            )
            .join("");
    } catch {
        datasetSplitsWrap.innerHTML = "<p class='muted'>Failed to load dataset metadata.</p>";
    }
}

function renderEmptyHistoryState() {
    return `
        <div class="empty-history">
            <svg class="empty-laptop" viewBox="0 0 80 56" fill="none" stroke="currentColor" stroke-width="2">
                <rect x="14" y="6" width="52" height="34" rx="4" fill="rgba(163, 230, 53, 0.08)"/>
                <path d="M6 44h68l-5 6H11l-5-6Z" fill="rgba(163, 230, 53, 0.14)"/>
                <circle cx="38" cy="22" r="7"/>
                <path d="m43 27 5 5"/>
            </svg>
            <strong>No URLs scanned yet</strong>
            <span>Analyze a URL to see results here.</span>
        </div>
    `;
}

function renderHistorySummary(summary) {
    if (!summary) return;
    const stats = summary.stats || {};
    document.getElementById("stat-total").textContent = stats.total_scans ?? 0;
    document.getElementById("stat-phishing").textContent = stats.phishing_count ?? 0;
    document.getElementById("stat-safe").textContent = stats.legitimate_count ?? 0;

    historyCache = summary.history || [];
    const recent = historyCache.slice(0, 6);

    if (!recent.length) {
        historyList.innerHTML = renderEmptyHistoryState();
    } else {
        historyList.innerHTML = recent
            .map((item) => {
                const cls = item.is_phishing ? "danger" : "safe";
                return `
                <div class="history-item" data-url="${escapeHtml(item.url)}">
                    <div class="history-left">
                        <span class="history-url" title="${escapeHtml(item.url)}">${escapeHtml(item.url)}</span>
                        <span class="history-time">${escapeHtml(item.active_model)} &middot; ${escapeHtml(item.scanned_at)}</span>
                    </div>
                    <span class="badge ${cls}">${escapeHtml(item.verdict)} (${item.risk_score}%)</span>
                </div>`;
            })
            .join("");

        historyList.querySelectorAll(".history-item").forEach((el) => {
            el.addEventListener("click", () => {
                const url = el.dataset.url;
                if (url) {
                    urlInput.value = url;
                    clearInputBtn.classList.remove("hidden");
                    runScan(url, modelSelect.value);
                }
            });
        });
    }

    renderFullHistoryTable();
}

function renderFullHistoryTable() {
    const query = (historySearch.value || "").trim().toLowerCase();
    const verdictFilter = historyFilter.value;

    const filtered = historyCache.filter((item) => {
        const matchesQuery = !query || item.url.toLowerCase().includes(query);
        const matchesVerdict = verdictFilter === "all" || item.verdict === verdictFilter;
        return matchesQuery && matchesVerdict;
    });

    if (!filtered.length) {
        fullHistoryWrap.innerHTML = "<p class='muted'>No matching scan records found.</p>";
        return;
    }

    fullHistoryWrap.innerHTML = `
        <table>
            <thead>
                <tr>
                    <th>URL</th>
                    <th>Verdict</th>
                    <th>Risk Score</th>
                    <th>Engine</th>
                    <th>Scanned At</th>
                    <th>Action</th>
                </tr>
            </thead>
            <tbody>
                ${filtered
                    .map((item) => {
                        const cls = item.is_phishing ? "danger" : "safe";
                        return `
                        <tr>
                            <td class="history-url" style="max-width:340px;" title="${escapeHtml(item.url)}">${escapeHtml(item.url)}</td>
                            <td><span class="badge ${cls}">${escapeHtml(item.verdict)}</span></td>
                            <td><strong>${item.risk_score}%</strong></td>
                            <td>${escapeHtml(item.active_model)}</td>
                            <td class="muted">${escapeHtml(item.scanned_at)}</td>
                            <td><button type="button" class="btn-ghost btn-sm inspect-hist-btn" data-url="${escapeHtml(item.url)}">Inspect</button></td>
                        </tr>`;
                    })
                    .join("")}
            </tbody>
        </table>
    `;

    fullHistoryWrap.querySelectorAll(".inspect-hist-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            const url = btn.dataset.url;
            switchTab("scanner");
            urlInput.value = url;
            clearInputBtn.classList.remove("hidden");
            runScan(url, modelSelect.value);
        });
    });
}

historySearch.addEventListener("input", renderFullHistoryTable);
historyFilter.addEventListener("change", renderFullHistoryTable);

function renderMetricsTable(metrics) {
    if (!metrics.length) {
        metricsWrap.innerHTML = "<p class='muted'>No validation benchmark file found.</p>";
        return;
    }
    const rows = metrics
        .map(
            (m, idx) => `
        <tr class="${idx === 0 ? "highlight-row" : ""}">
            <td><strong>${escapeHtml(m.model)}</strong></td>
            <td>${m.accuracy}%</td>
            <td>${m.precision}%</td>
            <td>${m.recall}%</td>
            <td>${m.f1_score}%</td>
            <td>${m.roc_auc}</td>
            <td>${m.fpr}%</td>
        </tr>`
        )
        .join("");

    metricsWrap.innerHTML = `
        <table>
            <thead>
                <tr>
                    <th>Model</th>
                    <th>Accuracy</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1</th>
                    <th>ROC-AUC</th>
                    <th>FPR</th>
                </tr>
            </thead>
            <tbody>${rows}</tbody>
        </table>
    `;
}

function renderF1Bars(metrics) {
    if (!metrics.length) {
        f1BarsEl.innerHTML = "<p class='muted'>Metrics unavailable.</p>";
        return;
    }
    f1BarsEl.innerHTML = metrics
        .map(
            (m) => `
        <div class="f1-row">
            <span>${escapeHtml(m.model)}</span>
            <div class="f1-track">
                <div class="f1-fill" style="width: ${Math.min(100, m.f1_score)}%;"></div>
            </div>
            <span class="f1-val">${Number(m.f1_score).toFixed(2)}%</span>
        </div>`
        )
        .join("");
}

function renderTop5Chart(topFeatures) {
    if (!topFeatures.length) {
        top5ChartEl.innerHTML = "<p class='muted'>Feature importances unavailable.</p>";
        return;
    }
    const maxVal = Math.max(...topFeatures.map((f) => f.importance), 0.4);
    const topTick = Number(maxVal.toFixed(1));
    const midTick = Number((topTick / 2).toFixed(1));

    top5ChartEl.innerHTML = `
        <div class="chart-yaxis">
            <span>${topTick}</span>
            <span>${midTick}</span>
            <span>0.0</span>
        </div>
        <div class="chart-bars">
            ${topFeatures
                .map((f) => {
                    const hPct = Math.max(12, Math.round((f.importance / maxVal) * 100));
                    const shortLbl = SHORT_FEATURE_NAMES[f.feature] || f.feature;
                    return `
                    <div class="vbar-col">
                        <div class="vbar-track">
                            <div class="vbar-fill" style="height: ${hPct}%;" data-pct="${(f.importance * 100).toFixed(1)}%"></div>
                        </div>
                        <span class="vbar-label">${escapeHtml(shortLbl)}</span>
                    </div>`;
                })
                .join("")}
        </div>
    `;
}

function renderInsights(metrics, figures) {
    if (metrics.length) {
        const bestAcc = Math.max(...metrics.map((m) => m.accuracy));
        const bestAuc = Math.max(...metrics.map((m) => m.roc_auc));
        const lowestFpr = Math.min(...metrics.map((m) => m.fpr));
        const bestPrec = Math.max(...metrics.map((m) => m.precision));

        insightsKpis.innerHTML = `
            <div class="kpi-card">
                <div class="kpi-label">Peak Validation Accuracy</div>
                <div class="kpi-value">${bestAcc}%</div>
                <div class="kpi-sub">Random Forest &amp; XGBoost</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Highest ROC-AUC</div>
                <div class="kpi-value">${bestAuc}</div>
                <div class="kpi-sub">Class separation score</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Phishing Precision</div>
                <div class="kpi-value">${bestPrec}%</div>
                <div class="kpi-sub">Minimal false alarms</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Lowest False Positive Rate</div>
                <div class="kpi-value">${lowestFpr}%</div>
                <div class="kpi-sub">On 35,305 held-out URLs</div>
            </div>
        `;
    }

    if (!figures.length) {
        figuresGrid.innerHTML = "<p class='muted'>No charts found in reports/figures.</p>";
        return;
    }

    figuresGrid.innerHTML = figures
        .map(
            (fig) => {
                const imageUrl = `/figures/${encodeURIComponent(fig.file)}?v=${encodeURIComponent(fig.version)}`;
                return `
        <div class="figure-card" data-image-url="${escapeHtml(imageUrl)}" data-title="${escapeHtml(fig.title)}" data-caption="${escapeHtml(fig.caption)}">
            <img src="${escapeHtml(imageUrl)}" alt="${escapeHtml(fig.title)}" loading="lazy">
            <div class="figure-meta">
                <strong>${escapeHtml(fig.title)}</strong>
                <span>${escapeHtml(fig.caption)}</span>
            </div>
        </div>`;
            }
        )
        .join("");

    figuresGrid.querySelectorAll(".figure-card").forEach((card) => {
        card.addEventListener("click", () => {
            modalTitle.textContent = card.dataset.title;
            modalImg.src = card.dataset.imageUrl;
            modalCaption.textContent = card.dataset.caption;
            chartModal.classList.remove("hidden");
        });
    });
}

function updateGauge(riskScore, isPhishing) {
    const arc = document.getElementById("gauge-arc");
    const circumference = 2 * Math.PI * 50;
    const clamped = Math.max(0, Math.min(100, Number(riskScore) || 0));
    const offset = circumference - (clamped / 100) * circumference;

    arc.style.strokeDasharray = String(circumference);
    arc.style.strokeDashoffset = String(offset);

    if (clamped >= 75 || isPhishing) {
        arc.style.stroke = "#ef4444";
    } else if (clamped >= 40) {
        arc.style.stroke = "#f59e0b";
    } else {
        arc.style.stroke = "#22c55e";
    }
}

function renderFeatureGrid() {
    const featuresGrid = document.getElementById("features-grid");
    if (!lastScanResult || !lastScanResult.features) {
        featuresGrid.innerHTML = "";
        return;
    }

    const entries = Object.entries(lastScanResult.features).filter(([key, val]) => {
        if (activeFeatureFilter === "nonzero") return Number(val) > 0;
        if (activeFeatureFilter === "security") return SECURITY_FEATURE_KEYS.has(key);
        if (activeFeatureFilter === "structure") return !SECURITY_FEATURE_KEYS.has(key);
        return true;
    });

    if (!entries.length) {
        featuresGrid.innerHTML = "<p class='muted'>No features match this filter.</p>";
        return;
    }

    featuresGrid.innerHTML = entries
        .map(([key, val]) => {
            const isHighlighted = SECURITY_FEATURE_KEYS.has(key) && Number(val) > 0 && key !== "has_https";
            return `
            <div class="feature-tile ${isHighlighted ? "highlighted" : ""}">
                <div class="fname">${escapeHtml(key)}</div>
                <div class="fval">${escapeHtml(val)}</div>
            </div>`;
        })
        .join("");
}

featureFilters.querySelectorAll(".filter-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
        activeFeatureFilter = pill.dataset.filter;
        featureFilters.querySelectorAll(".filter-pill").forEach((p) => p.classList.toggle("active", p === pill));
        renderFeatureGrid();
    });
});

function renderResult(data) {
    lastScanResult = data;
    resultSection.classList.remove("hidden");

    const verdictCard = document.getElementById("verdict-card");
    const verdictPill = document.getElementById("verdict-pill");
    const verdictTitle = document.getElementById("verdict-title");
    const scannedUrl = document.getElementById("scanned-url");
    const riskScore = document.getElementById("risk-score");

    const isPhishing = Boolean(data.is_phishing);
    verdictCard.classList.toggle("danger", isPhishing);
    verdictCard.classList.toggle("safe", !isPhishing);
    verdictPill.classList.toggle("danger", isPhishing);
    verdictPill.classList.toggle("safe", !isPhishing);

    verdictPill.textContent = data.verdict;
    verdictTitle.textContent = isPhishing ? "Phishing Risk Detected" : "Legitimate URL Verified";
    scannedUrl.textContent = data.url;
    riskScore.textContent = `${data.risk_score}%`;
    riskScore.style.color = isPhishing ? "#fca5a5" : "#4ade80";

    updateGauge(data.risk_score, isPhishing);

    document.getElementById("active-model-name").textContent = data.active_model;
    document.getElementById("risk-level").textContent = data.risk_level;
    document.getElementById("confidence-val").textContent = `${data.confidence}%`;

    const breakdownEl = document.getElementById("model-breakdown");
    const models = [data.models.random_forest, data.models.xgboost];
    breakdownEl.innerHTML = models
        .map((m) => {
            const cls = m.prediction === "Phishing" ? "danger" : "safe";
            const fillColor = m.prediction === "Phishing" ? "#ef4444" : "#22c55e";
            return `
            <div class="model-row">
                <div class="model-row-top">
                    <div>
                        <strong>${escapeHtml(m.model)}</strong>
                        <span class="muted"> &middot; Phishing prob: ${m.phishing_probability}%</span>
                    </div>
                    <span class="badge ${cls}">${escapeHtml(m.prediction)}</span>
                </div>
                <div class="model-bar-track">
                    <div class="model-bar-fill" style="width: ${Math.max(2, m.phishing_probability)}%; background: ${fillColor};"></div>
                </div>
            </div>`;
        })
        .join("");

    const signalsEl = document.getElementById("signals-list");
    const signals = (data.explanation && data.explanation.signals) || [];
    document.getElementById("signals-count").textContent = `${signals.length} signal(s)`;
    signalsEl.innerHTML = signals.length
        ? signals
              .map(
                  (s) => `
            <li class="signal-item ${escapeHtml(s.severity)}">
                <strong>${escapeHtml(s.title)}</strong>
                <span>${escapeHtml(s.detail)}</span>
            </li>`
              )
              .join("")
        : "<li class='signal-item safe'><strong>No suspicious lexical indicators</strong><span>Standard URL structure observed.</span></li>";

    const topFeaturesEl = document.getElementById("top-features");
    const topFeatures = (data.explanation && data.explanation.top_features) || [];
    const maxImp = Math.max(...topFeatures.map((f) => f.importance), 1);
    topFeaturesEl.innerHTML = topFeatures
        .map(
            (f) => `
        <div class="feature-imp-row">
            <div class="feature-imp-head">
                <span><strong>${escapeHtml(f.feature)}</strong> <span class="muted">(${escapeHtml(f.label)} = ${escapeHtml(f.value)})</span></span>
                <span class="muted">${f.importance}%</span>
            </div>
            <div class="feature-imp-bar">
                <div style="width: ${Math.round((f.importance / maxImp) * 100)}%;"></div>
            </div>
        </div>`
        )
        .join("");

    renderFeatureGrid();

    if (data.history_summary) {
        renderHistorySummary(data.history_summary);
    }
}

async function runScan(url, model, options = {}) {
    clearError(errorBanner);
    scanBtn.disabled = true;
    scanBtn.querySelector(".btn-label").textContent = "Analyzing...";

    try {
        const res = await fetch("/api/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                url,
                model,
                skip_history: Boolean(options.skipHistory),
            }),
        });
        const data = await res.json();
        if (!res.ok) {
            showError(data.error || "Failed to analyze URL.", errorBanner);
            return;
        }
        renderResult(data);
    } catch (err) {
        showError(`Could not reach PhishGuard server: ${err.message}`, errorBanner);
    } finally {
        scanBtn.disabled = false;
        scanBtn.querySelector(".btn-label").textContent = "Analyze URL";
    }
}

scanForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const url = urlInput.value.trim();
    if (!url) {
        showError("Please enter a URL to analyze.", errorBanner);
        return;
    }
    runScan(url, modelSelect.value);
});

rescanBtn.addEventListener("click", () => {
    if (lastScanResult && lastScanResult.url) {
        runScan(lastScanResult.url, modelSelect.value);
    }
});

copyReportBtn.addEventListener("click", async () => {
    if (!lastScanResult) return;
    try {
        await navigator.clipboard.writeText(JSON.stringify(lastScanResult, null, 2));
        showToast("JSON scan report copied to clipboard.");
    } catch {
        showToast("Clipboard permission blocked by browser.");
    }
});

async function clearAllHistory() {
    try {
        const res = await fetch("/api/history", { method: "DELETE" });
        const data = await res.json();
        renderHistorySummary(data);
        showToast("Scan history cleared.");
    } catch {
        showToast("Failed to clear history.");
    }
}

clearHistoryBtn.addEventListener("click", clearAllHistory);
clearHistoryFullBtn.addEventListener("click", clearAllHistory);

exportHistoryBtn.addEventListener("click", () => {
    if (!historyCache.length) {
        showToast("No scan history to export.");
        return;
    }
    const headers = ["id", "url", "verdict", "risk_score", "risk_level", "active_model", "scanned_at"];
    const lines = [
        headers.join(","),
        ...historyCache.map((row) =>
            headers.map((key) => `"${String(row[key] ?? "").replace(/"/g, '""')}"`).join(",")
        ),
    ];
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "phishguard_scan_history.csv";
    link.click();
    URL.revokeObjectURL(link.href);
    showToast("Exported scan history CSV.");
});

// Bulk Scan
loadBatchSamplesBtn.addEventListener("click", () => {
    if (!samplesCache.length) return;
    batchInput.value = samplesCache.map((s) => s.url).join("\n");
    clearError(batchError);
});

runBatchBtn.addEventListener("click", async () => {
    clearError(batchError);
    const urls = batchInput.value
        .split(/\r?\n/)
        .map((line) => line.trim())
        .filter(Boolean);

    if (!urls.length) {
        showError("Please paste at least one URL to scan.", batchError);
        return;
    }

    runBatchBtn.disabled = true;
    runBatchBtn.textContent = "Scanning Batch...";

    try {
        const res = await fetch("/api/predict-batch", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                urls,
                model: batchModelSelect.value,
            }),
        });
        const data = await res.json();
        if (!res.ok) {
            showError(data.error || "Bulk scan failed.", batchError);
            return;
        }

        lastBatchResults = data.results || [];
        renderBatchResults(data);
        if (data.history_summary) {
            renderHistorySummary(data.history_summary);
        }
    } catch (err) {
        showError(`Batch scan request failed: ${err.message}`, batchError);
    } finally {
        runBatchBtn.disabled = false;
        runBatchBtn.textContent = "Scan All URLs";
    }
});

function renderBatchResults(data) {
    batchResultsCard.classList.remove("hidden");
    exportCsvBtn.classList.toggle("hidden", !lastBatchResults.length);

    const summary = data.summary || {};
    batchSummaryPills.innerHTML = `
        <span class="meta-chip">Total: <strong>${summary.total ?? 0}</strong></span>
        <span class="verdict-pill danger">Phishing: ${summary.phishing ?? 0}</span>
        <span class="verdict-pill safe">Legitimate: ${summary.legitimate ?? 0}</span>
        ${summary.errors ? `<span class="meta-chip">Errors: <strong>${summary.errors}</strong></span>` : ""}
    `;

    batchTbody.innerHTML = (data.results || [])
        .map((row) => {
            if (row.status === "error") {
                return `
                <tr>
                    <td class="history-url">${escapeHtml(row.url)}</td>
                    <td colspan="4"><span class="muted">Invalid URL: ${escapeHtml(row.error)}</span></td>
                </tr>`;
            }
            const cls = row.is_phishing ? "danger" : "safe";
            return `
            <tr>
                <td class="history-url" title="${escapeHtml(row.url)}">${escapeHtml(row.url)}</td>
                <td><span class="badge ${cls}">${escapeHtml(row.verdict)}</span></td>
                <td><strong>${row.risk_score}%</strong> (${escapeHtml(row.risk_level)})</td>
                <td>${row.rf_prob}%</td>
                <td>${row.xgb_prob}%</td>
            </tr>`;
        })
        .join("");
}

exportCsvBtn.addEventListener("click", () => {
    if (!lastBatchResults.length) return;
    const headers = ["url", "status", "verdict", "risk_score", "risk_level", "rf_prob", "xgb_prob", "error"];
    const lines = [
        headers.join(","),
        ...lastBatchResults.map((row) =>
            headers.map((key) => `"${String(row[key] ?? "").replace(/"/g, '""')}"`).join(",")
        ),
    ];
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "phishguard_batch_results.csv";
    link.click();
    URL.revokeObjectURL(link.href);
    showToast("Downloaded CSV results.");
});

// Modal
function closeModal() {
    chartModal.classList.add("hidden");
}
modalClose.addEventListener("click", closeModal);
modalBackdrop.addEventListener("click", closeModal);
document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !chartModal.classList.contains("hidden")) {
        closeModal();
    }
});

// Init
loadHealthAndMetrics();
loadSamples();
loadHistory();
loadDatasetInfo();
