/**
 * ChurnGuard — Dashboard Application Logic
 *
 * Handles API calls, chart rendering, navigation, and prediction form.
 */

const API_BASE = window.location.origin + "/api";

// ─── State ───────────────────────────────────────────────────────────────────

let modelInfo = null;
let featureData = null;
let charts = {};

// ─── Init ────────────────────────────────────────────────────────────────────

document.addEventListener("DOMContentLoaded", () => {
    setupNavigation();
    checkAPIHealth();
    loadDashboardData();
    setupPredictionForm();
});

// ─── Navigation ──────────────────────────────────────────────────────────────

function setupNavigation() {
    document.querySelectorAll(".nav-link").forEach((link) => {
        link.addEventListener("click", (e) => {
            e.preventDefault();
            const section = link.dataset.section;
            if (!section) return;

            // Update active states
            document.querySelectorAll(".nav-link").forEach((l) => l.classList.remove("active"));
            link.classList.add("active");

            document.querySelectorAll(".section").forEach((s) => s.classList.remove("active"));
            const target = document.getElementById(section);
            if (target) target.classList.add("active");
        });
    });
}

// ─── API Health Check ────────────────────────────────────────────────────────

async function checkAPIHealth() {
    const dot = document.getElementById("api-status-dot");
    const text = document.getElementById("api-status-text");

    try {
        const res = await fetch(`${API_BASE}/health`);
        const data = await res.json();

        if (data.model_loaded) {
            dot.className = "status-dot online";
            text.textContent = "Model Active";
        } else {
            dot.className = "status-dot";
            text.textContent = "No Model";
        }
    } catch {
        dot.className = "status-dot offline";
        text.textContent = "API Offline";
    }
}

// ─── Dashboard Data ──────────────────────────────────────────────────────────

async function loadDashboardData() {
    try {
        // Load model info
        const infoRes = await fetch(`${API_BASE}/model/info`);
        if (infoRes.ok) {
            modelInfo = await infoRes.json();
            updateKPIs(modelInfo);
            renderModelComparisonChart(modelInfo);
            renderMetricsTable(modelInfo);
            renderRadarChart(modelInfo);
        }

        // Load feature importance
        const featRes = await fetch(`${API_BASE}/model/features`);
        if (featRes.ok) {
            featureData = await featRes.json();
            renderFeatureImportanceChart(featureData);
        }
    } catch (err) {
        console.warn("Dashboard data load error:", err);
    }
}

// ─── KPIs ────────────────────────────────────────────────────────────────────

function updateKPIs(info) {
    const nameEl = document.getElementById("kpi-model-name");
    const accEl = document.getElementById("kpi-accuracy-val");
    const aucEl = document.getElementById("kpi-auc-val");
    const featEl = document.getElementById("kpi-features-val");

    animateValue(nameEl, info.model_name);
    animateValue(accEl, (info.metrics.accuracy * 100).toFixed(1) + "%");
    animateValue(aucEl, (info.metrics.roc_auc * 100).toFixed(1) + "%");
    animateValue(featEl, info.n_features.toString());
}

function animateValue(el, value) {
    el.style.opacity = "0";
    el.style.transform = "translateY(8px)";
    setTimeout(() => {
        el.textContent = value;
        el.style.transition = "all 0.4s ease";
        el.style.opacity = "1";
        el.style.transform = "translateY(0)";
    }, 100);
}

// ─── Feature Importance Chart ────────────────────────────────────────────────

function renderFeatureImportanceChart(data) {
    const ctx = document.getElementById("feature-importance-chart");
    if (!ctx || !data?.features) return;

    const top10 = data.features.slice(0, 10);
    const labels = top10.map((f) => f.feature.replace(/^(num__|bin__|cat__)/, ""));
    const values = top10.map((f) => f.importance);

    if (charts.featureImportance) charts.featureImportance.destroy();

    charts.featureImportance = new Chart(ctx, {
        type: "bar",
        data: {
            labels,
            datasets: [{
                data: values,
                backgroundColor: createGradientColors(ctx, values.length),
                borderRadius: 6,
                borderSkipped: false,
            }],
        },
        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    backgroundColor: "rgba(18, 19, 28, 0.95)",
                    titleColor: "#f1f5f9",
                    bodyColor: "#94a3b8",
                    borderColor: "rgba(255,255,255,0.1)",
                    borderWidth: 1,
                    cornerRadius: 8,
                    padding: 12,
                },
            },
            scales: {
                x: {
                    grid: { color: "rgba(255,255,255,0.04)" },
                    ticks: { color: "#64748b", font: { size: 11 } },
                },
                y: {
                    grid: { display: false },
                    ticks: { color: "#94a3b8", font: { size: 11, weight: "500" } },
                },
            },
        },
    });
}

function createGradientColors(ctx, count) {
    const canvas = ctx.getContext ? ctx : ctx.canvas;
    const context = canvas.getContext("2d");
    const colors = [];
    for (let i = 0; i < count; i++) {
        const ratio = i / count;
        const r = Math.round(99 + (139 - 99) * ratio);
        const g = Math.round(102 + (92 - 102) * ratio);
        const b = Math.round(241 + (246 - 241) * ratio);
        colors.push(`rgba(${r}, ${g}, ${b}, 0.8)`);
    }
    return colors;
}

// ─── Model Comparison Chart ─────────────────────────────────────────────────

function renderModelComparisonChart(info) {
    const ctx = document.getElementById("model-comparison-chart");
    if (!ctx) return;

    // Try to get all_model_metrics from model info
    // If not available, use the current model's metrics
    const metricsLabels = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"];
    const metricsKeys = ["accuracy", "precision", "recall", "f1_score", "roc_auc"];

    const datasets = [];
    const modelColors = [
        { bg: "rgba(99, 102, 241, 0.7)", border: "#6366f1" },
        { bg: "rgba(16, 185, 129, 0.7)", border: "#10b981" },
        { bg: "rgba(245, 158, 11, 0.7)", border: "#f59e0b" },
    ];

    // Single model fallback
    datasets.push({
        label: info.model_name,
        data: metricsKeys.map((k) => info.metrics[k] || 0),
        backgroundColor: modelColors[0].bg,
        borderColor: modelColors[0].border,
        borderWidth: 2,
        borderRadius: 6,
    });

    if (charts.modelComparison) charts.modelComparison.destroy();

    charts.modelComparison = new Chart(ctx, {
        type: "bar",
        data: { labels: metricsLabels, datasets },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: { color: "#94a3b8", font: { size: 11 }, boxWidth: 12, borderRadius: 3 },
                },
                tooltip: {
                    backgroundColor: "rgba(18, 19, 28, 0.95)",
                    titleColor: "#f1f5f9",
                    bodyColor: "#94a3b8",
                    borderColor: "rgba(255,255,255,0.1)",
                    borderWidth: 1,
                    cornerRadius: 8,
                    callbacks: {
                        label: (ctx) => `${ctx.dataset.label}: ${(ctx.parsed.y * 100).toFixed(1)}%`,
                    },
                },
            },
            scales: {
                x: {
                    grid: { display: false },
                    ticks: { color: "#94a3b8", font: { size: 11 } },
                },
                y: {
                    min: 0, max: 1,
                    grid: { color: "rgba(255,255,255,0.04)" },
                    ticks: {
                        color: "#64748b",
                        font: { size: 11 },
                        callback: (v) => (v * 100).toFixed(0) + "%",
                    },
                },
            },
        },
    });
}

// ─── Metrics Table ───────────────────────────────────────────────────────────

function renderMetricsTable(info) {
    const tbody = document.getElementById("metrics-tbody");
    if (!tbody) return;
    tbody.innerHTML = "";

    const metrics = info.metrics;
    const row = document.createElement("tr");
    row.className = "best-row";
    row.innerHTML = `
        <td>${info.model_name} ★</td>
        <td>${(metrics.accuracy * 100).toFixed(2)}%</td>
        <td>${(metrics.precision * 100).toFixed(2)}%</td>
        <td>${(metrics.recall * 100).toFixed(2)}%</td>
        <td>${(metrics.f1_score * 100).toFixed(2)}%</td>
        <td>${(metrics.roc_auc * 100).toFixed(2)}%</td>
    `;
    tbody.appendChild(row);
}

// ─── Radar Chart ─────────────────────────────────────────────────────────────

function renderRadarChart(info) {
    const ctx = document.getElementById("metrics-radar-chart");
    if (!ctx) return;

    const labels = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"];
    const keys = ["accuracy", "precision", "recall", "f1_score", "roc_auc"];
    const values = keys.map((k) => info.metrics[k] || 0);

    if (charts.radar) charts.radar.destroy();

    charts.radar = new Chart(ctx, {
        type: "radar",
        data: {
            labels,
            datasets: [{
                label: info.model_name,
                data: values,
                backgroundColor: "rgba(99, 102, 241, 0.15)",
                borderColor: "#6366f1",
                pointBackgroundColor: "#6366f1",
                pointBorderColor: "#fff",
                pointBorderWidth: 1,
                pointRadius: 5,
                borderWidth: 2,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: { color: "#94a3b8", font: { size: 12 } },
                },
                tooltip: {
                    backgroundColor: "rgba(18, 19, 28, 0.95)",
                    titleColor: "#f1f5f9",
                    bodyColor: "#94a3b8",
                    callbacks: {
                        label: (ctx) => `${ctx.label}: ${(ctx.parsed.r * 100).toFixed(1)}%`,
                    },
                },
            },
            scales: {
                r: {
                    min: 0, max: 1,
                    grid: { color: "rgba(255,255,255,0.06)" },
                    angleLines: { color: "rgba(255,255,255,0.06)" },
                    pointLabels: { color: "#94a3b8", font: { size: 12, weight: "500" } },
                    ticks: {
                        display: false,
                        stepSize: 0.2,
                    },
                },
            },
        },
    });
}

// ─── Prediction Form ─────────────────────────────────────────────────────────

function setupPredictionForm() {
    const form = document.getElementById("prediction-form");
    if (!form) return;

    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        await submitPrediction(form);
    });
}

async function submitPrediction(form) {
    const btn = document.getElementById("predict-btn");
    btn.classList.add("loading");
    btn.textContent = "Analyzing...";

    try {
        const formData = new FormData(form);
        const payload = {};

        formData.forEach((value, key) => {
            if (key === "SeniorCitizen" || key === "tenure") {
                payload[key] = parseInt(value, 10);
            } else if (key === "MonthlyCharges" || key === "TotalCharges") {
                payload[key] = parseFloat(value);
            } else {
                payload[key] = value;
            }
        });

        const res = await fetch(`${API_BASE}/predict`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });

        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || "Prediction failed");
        }

        const result = await res.json();
        displayResults(result);
    } catch (err) {
        alert("Prediction error: " + err.message);
    } finally {
        btn.classList.remove("loading");
        btn.innerHTML = `
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <circle cx="11" cy="11" r="8"/><path d="M21 21l-4.35-4.35"/>
            </svg>
            Analyze Churn Risk
        `;
    }
}

// ─── Display Results ─────────────────────────────────────────────────────────

function displayResults(result) {
    const placeholder = document.getElementById("results-placeholder");
    const content = document.getElementById("results-content");

    placeholder.style.display = "none";
    content.style.display = "block";

    // Animate gauge
    const prob = result.churn_probability;
    animateGauge(prob);

    // Risk badge
    const riskBadge = document.getElementById("risk-badge");
    riskBadge.className = `risk-badge ${result.risk_level.toLowerCase()}`;
    document.getElementById("risk-value").textContent = result.risk_level;

    // Prediction badge
    const predBadge = document.getElementById("prediction-badge");
    predBadge.className = `prediction-badge ${result.churn_prediction === 1 ? "churn" : "no-churn"}`;
    document.getElementById("prediction-value").textContent = result.churn_label;

    // Top factors
    renderFactors(result.top_features);
}

function animateGauge(probability) {
    const arc = document.getElementById("gauge-arc");
    const valueEl = document.getElementById("gauge-value");
    const maxDash = 251;
    const targetDash = probability * maxDash;

    // Animate arc
    let currentDash = 0;
    const duration = 1000;
    const startTime = performance.now();

    function animate(now) {
        const elapsed = now - startTime;
        const progress = Math.min(elapsed / duration, 1);
        const eased = 1 - Math.pow(1 - progress, 3); // ease-out cubic

        currentDash = eased * targetDash;
        arc.setAttribute("stroke-dasharray", `${currentDash} ${maxDash}`);

        const currentProb = eased * probability * 100;
        valueEl.textContent = currentProb.toFixed(1) + "%";

        // Color based on probability
        if (probability < 0.3) {
            valueEl.style.color = "#10b981";
        } else if (probability < 0.6) {
            valueEl.style.color = "#f59e0b";
        } else {
            valueEl.style.color = "#ef4444";
        }

        if (progress < 1) requestAnimationFrame(animate);
    }

    requestAnimationFrame(animate);
}

function renderFactors(factors) {
    const container = document.getElementById("factors-list");
    container.innerHTML = "";

    const top5 = (factors || []).slice(0, 5);
    const maxVal = top5.length > 0 ? top5[0].importance : 1;

    top5.forEach((factor, i) => {
        const barWidth = (factor.importance / maxVal) * 100;
        const div = document.createElement("div");
        div.className = "factor-item";
        div.style.animationDelay = `${i * 0.1}s`;
        div.innerHTML = `
            <div class="factor-rank">${i + 1}</div>
            <div class="factor-info">
                <div class="factor-name">${factor.feature}</div>
                <div class="factor-bar-bg">
                    <div class="factor-bar" style="width: 0%"></div>
                </div>
            </div>
            <div class="factor-value">${factor.importance.toFixed(4)}</div>
        `;
        container.appendChild(div);

        // Animate bar
        setTimeout(() => {
            div.querySelector(".factor-bar").style.width = barWidth + "%";
        }, 100 + i * 80);
    });
}
