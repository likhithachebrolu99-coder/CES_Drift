"""CES COVID-19 Drift Observatory — run with: python -m streamlit run app.py"""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from scipy.stats import chi2_contingency

st.set_page_config(page_title="CES | COVID-19 Drift Observatory", page_icon="🧬", layout="wide",
                   initial_sidebar_state="expanded")
ROOT = Path(__file__).resolve().parent
TARGET = "High lead-Food-Away Spending"
COVID_DATE = pd.Timestamp("2020-03-11")
PURPLE, CYAN, PINK, AMBER, GREEN, RED, SLATE = "#a78bfa", "#45d9e8", "#f78bc9", "#ffc078", "#6ee7b7", "#ff6b81", "#7c83a6"
PSI_MODERATE, PSI_MAJOR = 0.10, 0.20            # same thresholds as the notebook's alert rules

st.markdown("""<style>
.stApp {background: radial-gradient(ellipse at 75% 0%, #281356 0%, #0c1025 40%, #080c19 80%);color:#e8e9fa}
[data-testid="stSidebar"] {background:#13162e;border-right:1px solid #34355c}
[data-testid="stMetric"] {background:#1b1c39;border:1px solid #3a3c63;padding:15px;border-radius:15px}
[data-testid="stMetricValue"] {color:#c4b5fd}
div.stButton > button {background:#4f46b9;color:#fff;border:1px solid #8177ee;border-radius:9px}
div.stButton > button:hover {background:#6960e7;color:#fff}
[data-testid="stTabs"] button {font-weight:650}
.hero {border:1px solid #504b8b;border-radius:20px;padding:24px 30px;margin-bottom:20px;
 background:radial-gradient(circle at 87% 25%,rgba(91,64,228,.38),transparent 30%),linear-gradient(110deg,#17152e,#17183e)}
.hero h1 {font-size:2.15rem;color:#fff;margin:.15rem 0}
.hero small {letter-spacing:.16em;color:#78e4ef;font-weight:700}
.hero p {color:#bbc1dd;margin-bottom:0}
.phase {border-left:4px solid var(--c);background:#16183a;border-radius:0 12px 12px 0;padding:12px 18px;margin:4px 0 16px}
.phase b {color:var(--c);font-size:1.05rem} .phase span {color:#c9cde6}
</style>""", unsafe_allow_html=True)

# ======================================================================= data
@st.cache_data(show_spinner=False)
def read_csv(name):
    for path in (ROOT / name, ROOT / "data" / name, ROOT / "results" / name, ROOT / "monitoring_output" / name):
        if path.is_file():
            return pd.read_csv(path), str(path)
    return None, None

@st.cache_data(show_spinner=False)
def model_summary():
    for name in ("model_results.json", "Model_results.json"):      # Linux / Streamlit Cloud are case-sensitive
        path = ROOT / name
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                return None
    return None

def normalise(mon):
    """Accept both notebook versions: map older column/metric names onto one schema."""
    mon = mon.copy()
    mon["ts"] = pd.to_datetime(mon["ts"], errors="coerce")
    mon["available_at"] = pd.to_datetime(mon["available_at"], errors="coerce") if "available_at" in mon else mon["ts"]
    mon["available_at"] = mon["available_at"].fillna(mon["ts"])
    mon["value"] = pd.to_numeric(mon["value"], errors="coerce")
    mon["feature"] = mon["feature"].fillna("all").astype(str) if "feature" in mon else "all"
    mon["alert"] = pd.to_numeric(mon.get("alert", 0), errors="coerce").fillna(0).astype(int)
    for c in ("ref_mean", "lower", "upper"):
        mon[c] = pd.to_numeric(mon[c], errors="coerce") if c in mon else np.nan
    mon["category"] = mon["category"].replace({"input_univariate": "input", "input_multivariate": "input_mv"})
    score_rows = (mon["category"] == "input") & (mon["feature"] == "score")          # old file: score PSI lived in input
    mon.loc[score_rows & (mon["metric"] == "psi"), ["category", "metric"]] = ["output", "score_psi"]
    mon = mon[~(score_rows & (mon["category"] == "input"))]
    mon.loc[(mon["category"] == "input") & mon["metric"].isin(["ks_pvalue", "chi2_pvalue"]), "metric"] = "p_value"
    mon["metric"] = mon["metric"].replace({"pred_class_chi2_pvalue": "split_p_value", "near_boundary_share": "near_threshold"})
    epr = (mon["category"] == "performance_estimated") & (mon["metric"] == "expected_positive_rate")
    mon.loc[epr, "category"] = "output"
    return mon.dropna(subset=["ts"])

raw, raw_path = read_csv("ces.csv")
mon, mon_path = read_csv("monitoring_metrics.csv")
if raw is None:
    st.error(f"Could not find ces.csv beside app.py (checked {ROOT}) or in data/, results/, monitoring_output/.")
    st.stop()
if TARGET not in raw or "Date" not in raw:
    st.error(f"ces.csv is missing required columns: Date and/or {TARGET}.")
    st.stop()
raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce")
raw = raw.dropna(subset=["Date"]).copy()
raw["Year"] = raw["Date"].dt.year
raw["Quarter"] = raw["Date"].dt.to_period("Q").astype(str)
raw[TARGET] = pd.to_numeric(raw[TARGET], errors="coerce")
raw["Food-Away Share"] = raw["Food-Away"] / raw["Food-Total"].replace(0, np.nan)

if mon is not None:
    if not {"ts", "category", "metric", "value"}.issubset(mon.columns):
        st.warning("monitoring_metrics.csv lacks the ts/category/metric/value columns; monitoring tabs are disabled.")
        mon = None
    else:
        mon = normalise(mon)
MODEL = model_summary()

LABEL_FREE = {"input", "input_mv", "output", "data_quality", "utilization", "utilization_segment"}
NAMES = {"psi": "PSI", "p_value": "distribution test", "split_p_value": "predicted 0/1 split shifted",
         "expected_positive_rate": "expected high spenders", "targeted_rate": "share predicted high-spending",
         "score_psi": "score PSI", "near_threshold": "share near the decision boundary",
         "mean_score": "average predicted probability", "mean_confidence_margin": "average distance from boundary",
         "score_p90": "90th-percentile score", "pca_reconstruction_error": "multivariate (PCA) drift"}

# ===================================================================== helpers
def chart_style(fig, height=420, pct=False):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#151a31",
                      font=dict(family="Arial", color="#e1e5fa", size=12), height=height,
                      margin=dict(l=30, r=28, t=65, b=65), hovermode="closest",
                      hoverlabel=dict(bgcolor="#302753", bordercolor="#8b80e9", font=dict(color="#ffffff", size=13)),
                      legend=dict(orientation="h", y=-0.22, x=0, title=None))
    fig.update_xaxes(gridcolor="#333950", zerolinecolor="#333950")
    fig.update_yaxes(gridcolor="#333950", zerolinecolor="#333950")
    if pct:
        fig.update_yaxes(ticksuffix="%")
    return fig

def show(fig, height=420, pct=False):
    st.plotly_chart(chart_style(fig, height, pct), width="stretch",
                    config={"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 3}})

def metric_slice(category, metric, feature=None):
    if mon is None:
        return pd.DataFrame()
    d = mon[(mon["category"] == category) & (mon["metric"] == metric)]
    if feature is not None:
        d = d[d["feature"] == feature]
    return d.sort_values("ts")

def knowable(d, cutoff):
    return d[(d["ts"] <= cutoff) & (d["available_at"] <= cutoff)]

def events(fig, cutoff=None):
    fig.add_vline(x=COVID_DATE, line_dash="dot", line_color=RED, line_width=1)
    fig.add_annotation(x=COVID_DATE, y=1, yref="paper", text="WHO pandemic", showarrow=False,
                       font=dict(color=RED, size=11), xanchor="left", yanchor="bottom")
    if cutoff is not None:
        fig.add_vline(x=cutoff, line_dash="dash", line_color=SLATE, line_width=1)
    return fig

def band(fig, d):
    if show_normal and {"lower", "upper"}.issubset(d.columns):
        lo, hi = d["lower"].dropna(), d["upper"].dropna()
        if len(lo) and len(hi):
            fig.add_hrect(y0=lo.iloc[0], y1=hi.iloc[0], fillcolor=PURPLE, opacity=.11, line_width=0,
                          annotation_text="2019 normal range", annotation_font_color=PURPLE, annotation_position="top left")

def alert_label(row):
    name = NAMES.get(row["metric"], row["metric"])
    return name if row["category"] == "output" else f"{row['feature']} · {name}"

# ===================================================================== sidebar
ss = st.session_state
monitor_dates = sorted(pd.to_datetime(mon.loc[mon["ts"].dt.year == 2020, "ts"].unique())) if mon is not None else []
if "pending" in ss:                                   # applied before the slider is created
    ss["as_of"] = ss.pop("pending")
if monitor_dates and ss.get("as_of") not in monitor_dates:
    ss["as_of"] = monitor_dates[-1]
ss.setdefault("playing", False)

def step(delta):
    i = monitor_dates.index(ss["as_of"])
    ss["as_of"] = monitor_dates[min(max(i + delta, 0), len(monitor_dates) - 1)]
    ss["playing"] = False

def play():
    ss["as_of"], ss["playing"] = monitor_dates[0], True

st.sidebar.markdown("## 🧬 CES Intelligence")
st.sidebar.caption("Pandemic-era model observability")
st.sidebar.divider()
if monitor_dates:
    selected_time = pd.Timestamp(st.sidebar.select_slider(
        "Production replay · through", options=monitor_dates, key="as_of",
        format_func=lambda v: pd.Timestamp(v).strftime("%b %Y")))
    b1, b2, b3 = st.sidebar.columns(3)
    b1.button("◀", on_click=step, args=(-1,), width="stretch", help="Previous month")
    b2.button("▶ Play", on_click=play, width="stretch", help="Replay 2020 from January")
    b3.button("▶|", on_click=step, args=(1,), width="stretch", help="Next month")
    speed = st.sidebar.slider("Seconds per month", 0.5, 3.0, 1.5, 0.5)
else:
    selected_time = pd.Timestamp("2020-11-01")
    st.sidebar.info("Add monitoring_metrics.csv for the 2020 timeline controls.")

hindsight = st.sidebar.toggle("🔮 Reveal delayed 2020 outcomes", value=False,
                              help="Off = what monitoring could know on that date. On = retrospective ground truth.")
show_normal = st.sidebar.toggle("Show reference bands", value=True)
st.sidebar.divider()
st.sidebar.caption("Train 2017–2018 · Validate 2019 · Production 2020")
st.sidebar.caption("Q4 2020 contains October–November only.")
if MODEL:
    st.sidebar.caption(f"Decision threshold {MODEL.get('threshold', float('nan')):.3f}")

# ======================================================================= hero
st.markdown("""<div class="hero"><small>CES / COVID-19 RESEARCH LAB</small>
<h1>Consumer Drift Observatory</h1><p>Monitoring how a pre-pandemic machine learning model behaves when household
spending patterns change, and what could be known, when.</p></div>""", unsafe_allow_html=True)

def phase(t):
    if t < pd.Timestamp("2020-03-01"):
        return GREEN, "🟢 Business as usual", "Production has started; inputs and predictions look like 2019."
    if t < pd.Timestamp("2020-05-01"):
        return AMBER, "🤫 Silent failure", "The pandemic is declared. Inputs barely move, but households' next-quarter spending is collapsing."
    if t < pd.Timestamp("2020-07-01"):
        return RED, "🚨 Loud drift", "Restaurant spending collapses: inputs and the predicted split raise label-free alarms."
    return CYAN, "🧾 Truth arrives", "Labels for early 2020 land and confirm the model was failing months ago."

if mon is not None and monitor_dates:
    col, title, text = phase(selected_time)
    st.markdown(f'<div class="phase" style="--c:{col}"><b>{title} · {selected_time:%B %Y}</b><br><span>{text}</span></div>',
                unsafe_allow_html=True)
    if ss.get("playing"):
        i = monitor_dates.index(selected_time) + 1
        st.progress(i / len(monitor_dates), text=f"▶ Replaying 2020 · month {i} of {len(monitor_dates)}")

    now = mon[(mon["ts"] == selected_time) & mon["category"].isin(LABEL_FREE)]
    prev_t = monitor_dates[monitor_dates.index(selected_time) - 1] if selected_time != monitor_dates[0] else None
    n_now = int(now["alert"].sum())
    n_prev = int(mon[(mon["ts"] == prev_t) & mon["category"].isin(LABEL_FREE)]["alert"].sum()) if prev_t is not None else n_now
    tr = metric_slice("output", "targeted_rate")
    tr_now = tr[tr["ts"] == selected_time]
    psi_now = mon[(mon["ts"] == selected_time) & (mon["category"] == "input") & (mon["metric"] == "psi")]
    real = knowable(metric_slice("performance_realized", "precision"), selected_time)
    k = st.columns(4)
    k[0].metric("Label-free alerts", n_now, f"{n_now - n_prev:+d} vs last month", delta_color="inverse")
    if len(tr_now):
        r = tr_now.iloc[0]
        k[1].metric("Predicted high-spending", f"{r['value']:.1%}", f"{(r['value'] - r['ref_mean']) * 100:+.1f} pts vs 2019")
    if len(psi_now):
        top = psi_now.sort_values("value").iloc[-1]
        k[2].metric("Largest input shift (PSI)", f"{top['value']:.3f}", top["feature"], delta_color="off")
    if len(real):
        r = real.iloc[-1]
        k[3].metric("Realized precision (latest known)", f"{r['value']:.2f}", f"{r['value'] - r['ref_mean']:+.2f} vs 2019")
    else:
        k[3].metric("Realized precision", "—", "awaiting labels", delta_color="off")

p_over, p_hist, p_input, p_pred, p_perf, p_alert, p_method = st.tabs([
    "🌍 Overview", "📚 Training 2017–19", "🧪 Input drift", "🎯 Predictions", "📈 Performance", "🚨 Alerts", "📖 Methods"])

train = raw[raw["Year"].isin([2017, 2018])]
valid = raw[raw["Year"] == 2019]
prod = raw[raw["Year"] == 2020]

# =================================================================== overview
with p_over:
    k = st.columns(4)
    k[0].metric("Households in dataset", f"{len(raw):,}")
    k[1].metric("Train · 2017–18", f"{len(train):,}", f"{train[TARGET].mean():.1%} high spenders", delta_color="off")
    k[2].metric("Validation · 2019", f"{len(valid):,}", f"{valid[TARGET].mean():.1%} high spenders", delta_color="off")
    k[3].metric("Production · 2020", f"{len(prod):,}", f"{prod[TARGET].mean():.1%} high spenders", delta_color="off")

    q = raw.groupby("Quarter", sort=True)[TARGET].agg(households="size", positive_rate="mean", positives="sum").reset_index()
    q["positive_pct"] = q["positive_rate"] * 100
    fig = go.Figure(go.Bar(x=q["Quarter"], y=q["positive_pct"], name="Positive-label rate",
                           marker_color=[PURPLE if v < "2020" else PINK for v in q["Quarter"]],
                           text=[f"{v:.1f}%" for v in q["positive_pct"]], textposition="outside",
                           customdata=np.column_stack([q["households"], q["positives"]]),
                           hovertemplate="<b>%{x}</b><br>Positive rate: %{y:.2f}%<br>Households: %{customdata[0]:,.0f}"
                                         "<br>Positive households: %{customdata[1]:,.0f}<extra></extra>"))
    base_rate = raw.loc[raw["Year"] <= 2019, TARGET].mean() * 100
    fig.add_hline(y=base_rate, line_dash="dash", line_color=GREEN, annotation_text=f"2017–19 average {base_rate:.1f}%",
                  annotation_font_color=GREEN)
    fig.add_vline(x=11.5, line_dash="dot", line_color=AMBER, annotation_text="2020 production begins",
                  annotation_font_color=AMBER)
    fig.update_layout(title="High-spending households by calendar quarter (the label)", xaxis_title="Quarter",
                      yaxis_title="Positive-label rate (%)")
    show(fig, 440, pct=True)
    st.info("Retrospective view: the label rate fell from ≈10% to 3.8% in Q1 2020 (its labels describe Q2 lockdown "
            "spending). This is target-label shift; whether the model degraded is tested in the Performance tab.")

    if mon is not None:
        lf = mon[mon["category"].isin(LABEL_FREE) & (mon["alert"] == 1) & (mon["ts"].dt.year == 2020)
                 & (mon["ts"] <= selected_time)]
        counts = lf.groupby(["ts", "category"]).size().unstack(fill_value=0)
        fig = go.Figure()
        for cat, colr in [("input", AMBER), ("output", PURPLE), ("input_mv", CYAN), ("data_quality", SLATE), ("utilization", GREEN)]:
            if cat in counts:
                fig.add_bar(x=counts.index, y=counts[cat], name=f"{cat.replace('_', ' ')} alerts", marker_color=colr)
        rv = metric_slice("performance_realized", "precision")
        rv = rv[(rv["alert"] == 1) & (rv["available_at"] <= selected_time)]
        if len(rv):
            fig.add_scatter(x=rv["available_at"], y=[0.4] * len(rv), mode="markers", name="labels reveal a failure",
                            marker=dict(symbol="x", size=13, color=RED), customdata=rv["ts"].dt.strftime("%b %Y"),
                            hovertemplate="Labels for the %{customdata} window arrive<extra></extra>")
        fig.update_layout(barmode="stack", title="Alerts over 2020: label-free alarms vs when labels revealed failures",
                          xaxis_range=[pd.Timestamp("2019-12-15"), pd.Timestamp("2021-04-15")])
        show(events(fig, selected_time), 360)

# ==================================================================== training
with p_hist:
    st.subheader("How the model learned: 2017 → 2019")
    hist = raw[raw["Year"].between(2017, 2019)].copy()
    yr = hist.groupby("Year")[TARGET].agg(households="size", positive_rate="mean").reset_index()
    yr["positive_pct"] = 100 * yr["positive_rate"]
    c1, c2 = st.columns([3, 2])
    with c1:
        fig = px.bar(yr, x="Year", y="positive_pct", text="positive_pct", color=yr["Year"].astype(str),
                     color_discrete_sequence=[PURPLE, CYAN, PINK], custom_data=["households"],
                     title="Class balance stayed ≈ 90/10 for three years")
        fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside",
                          hovertemplate="Year: %{x}<br>Positive rate: %{y:.2f}%<br>Households: %{customdata[0]:,.0f}<extra></extra>")
        fig.update_layout(xaxis=dict(tickmode="array", tickvals=[2017, 2018, 2019]), yaxis_title="Positive-label rate (%)",
                          showlegend=False, yaxis_range=[0, 14])
        show(fig, 380, pct=True)
    with c2:
        st.markdown("#### Model development protocol")
        st.markdown("**Training:** 2017–2018 (5-fold CV, calibration, threshold)  \n"
                    "**Validation & drift reference:** 2019, never seen in training  \n"
                    "**Production simulation:** 2020, excluded from all tuning")
        st.caption("Food-Away / Food-Home / Food-Total are *current-quarter* spending, known when the household is "
                   "scored, while the label is *next* quarter's spending, so they are legitimate predictors, not leakage.")
        base = hist[TARGET].value_counts().reindex([0, 1], fill_value=0)
        rows = []
        for qq in range(1, 5):
            y = prod.loc[prod["Date"].dt.quarter == qq, TARGET]
            if len(y):
                rows.append({"Period": f"Q{qq} 2020", "High spenders": f"{y.mean():.1%}",
                             "χ² p vs 2017–19": chi2_contingency([base.values, y.value_counts().reindex([0, 1], fill_value=0).values])[1]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={"χ² p vs 2017–19": st.column_config.NumberColumn(format="%.4f")})

    if MODEL:
        c1, c2 = st.columns([2, 3])
        with c1:
            st.markdown("#### Model selection · 5-fold CV on 2017–18")
            cv = pd.DataFrame(MODEL.get("cv", [])).sort_values("CV PR-AUC", ascending=False)
            if len(cv):
                cv.insert(0, " ", ["🏆"] + [""] * (len(cv) - 1))
                st.dataframe(cv, hide_index=True, width="stretch", column_config={
                    "CV ROC-AUC": st.column_config.NumberColumn(format="%.3f"),
                    "CV PR-AUC": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=0.6)})
                st.caption("Random guessing would score PR-AUC ≈ 0.095 (the positive rate).")
        with c2:
            pf = pd.DataFrame(MODEL.get("performance", []))
            if len(pf):
                fig = go.Figure()
                for m, colr in [("PR-AUC", CYAN), ("Precision", PINK), ("F1", PURPLE)]:
                    if m in pf:
                        fig.add_bar(x=pf["Period"], y=pf[m], name=m, marker_color=colr,
                                    text=[f"{v:.2f}" for v in pf[m]], textposition="outside")
                fig.update_layout(barmode="group", title="Realized performance: 2019 vs 2020 quarters", yaxis_range=[0, .75])
                show(fig, 380)
    else:
        st.info("Optional: save model_results.json from the notebook (Step 5e) to show model selection and performance.")

    choices = [v for v in ["Food-Away", "Food-Away Share", "Food-Home", "Food-Total", "Income Before Taxes",
                           "People", "Number of Bedrooms"] if v in raw]
    c1, c2 = st.columns([1, 3])
    chosen = c1.selectbox("Explore an input", choices)
    focus = c1.checkbox("Trim to 1st–99th percentile", value=True)
    compare_2020 = c1.checkbox(f"Add the window ending {selected_time:%b %Y}", value=True)
    view = hist[["Year", chosen]].dropna().copy()
    view["Group"] = view["Year"].astype(str)
    if compare_2020:
        w = raw[(raw["Date"] > selected_time - pd.DateOffset(months=3)) & (raw["Date"] <= selected_time)][[chosen]].dropna()
        view = pd.concat([view, w.assign(Group=f"Window {selected_time:%b %Y}")])
    if focus and chosen != "People":
        lo, hi = hist[chosen].quantile([.01, .99])
        view = view[view[chosen].between(lo, hi)]
    fig = px.histogram(view, x=chosen, color="Group", nbins=35, barmode="overlay", opacity=.6,
                       color_discrete_map={"2017": PURPLE, "2018": CYAN, "2019": PINK, f"Window {selected_time:%b %Y}": AMBER},
                       histnorm="probability", title=f"{chosen}: pre-pandemic years vs the selected 2020 window")
    fig.update_layout(yaxis_title="Fraction of records", xaxis_title=chosen)
    with c2:
        show(fig, 400)

# ===================================================================== input
with p_input:
    st.subheader(f"Input distribution monitoring · through {selected_time:%b %Y}")
    psi = metric_slice("input", "psi")
    if psi.empty:
        st.info("Place monitoring_metrics.csv beside app.py to enable drift monitoring.")
    else:
        psi = psi[psi["ts"] <= selected_time]
        heat = psi.pivot_table(index="feature", columns="ts", values="value", aggfunc="mean")
        heat = heat.loc[heat.max(axis=1).sort_values().index]                # most-drifted on top
        heat.columns = heat.columns.strftime("%Y-%m")
        fig = px.imshow(heat, aspect="auto", zmin=0, zmax=.3,
                        color_continuous_scale=[[0, "#193d50"], [PSI_MODERATE / .3, "#39b9c5"],
                                                [PSI_MAJOR / .3, "#f2be77"], [1, "#ee7b9c"]],
                        labels={"x": "Monitoring window (3 months ending)", "y": "", "color": "PSI"},
                        title="Population Stability Index · every feature vs 2019")
        fig.update_traces(hovertemplate="<b>%{y}</b><br>Window %{x}<br>PSI: %{z:.3f}<extra></extra>", xgap=2, ygap=2)
        show(fig, 600)

        c1, c2 = st.columns(2)
        feature_list = heat.index[::-1].tolist()
        feature = c1.selectbox("Input feature", feature_list)
        s = psi[psi["feature"] == feature]
        fig = go.Figure(go.Scatter(x=s["ts"], y=s["value"], mode="lines+markers", line=dict(color=CYAN, width=3),
                                   marker=dict(size=9, color=np.where(s["value"] >= PSI_MAJOR, PINK, CYAN)),
                                   hovertemplate="%{x|%b %Y}<br>PSI %{y:.3f}<extra></extra>"))
        fig.add_hline(y=PSI_MODERATE, line_dash="dash", line_color=AMBER, annotation_text="Moderate 0.10")
        fig.add_hline(y=PSI_MAJOR, line_dash="dash", line_color=PINK, annotation_text="Major 0.20")
        fig.update_layout(title=f"PSI trend · {feature}", yaxis_title="PSI", yaxis_rangemode="tozero")
        with c1:
            show(events(fig, selected_time), 360)
        with c2:
            st.markdown("&nbsp;")
            if feature in raw and feature != "Region":
                ref = valid[feature].dropna()
                cur = raw[(raw["Date"] > selected_time - pd.DateOffset(months=3)) & (raw["Date"] <= selected_time)][feature].dropna()
                hi = ref.quantile(.98)
                fig = go.Figure()
                fig.add_histogram(x=ref.clip(upper=hi), name="2019 reference", histnorm="probability", marker_color=PURPLE, opacity=.6, nbinsx=30)
                fig.add_histogram(x=cur.clip(upper=hi), name=f"Window {selected_time:%b %Y}", histnorm="probability", marker_color=AMBER, opacity=.6, nbinsx=30)
                fig.update_layout(barmode="overlay", title=f"{feature}: 2019 vs current window", yaxis_tickformat=".0%")
                show(fig, 360)
                pv = metric_slice("input", "p_value", feature)
                pv = pv[pv["ts"] == selected_time]
                if len(pv):
                    st.caption(f"KS test p-value = {pv['value'].iloc[0]:.2g}"
                               + (" → **distribution shift detected**" if pv["value"].iloc[0] < 0.01 else " → no significant shift"))
            else:
                st.caption("Distribution view available for numeric features in ces.csv.")
        st.caption("PSI cutoffs are heuristics. Each window holds ~520 households, so read borderline values cautiously.")

# ================================================================= predictions
with p_pred:
    st.subheader("Label-free prediction monitoring: did what the model *predicts* change?")
    tr = metric_slice("output", "targeted_rate")
    if tr.empty:
        st.info("Add monitoring_metrics.csv to display model output signals.")
    else:
        tr = tr[tr["ts"] <= selected_time]
        c1, c2 = st.columns(2)
        fig = go.Figure()
        fig.add_bar(x=tr["ts"], y=(1 - tr["value"]) * 100, name="Predicted 0 (not targeted)", marker_color="#2d3566")
        fig.add_bar(x=tr["ts"], y=tr["value"] * 100, name="Predicted 1 (high spender)", marker_color=PINK,
                    text=[f"{v:.0%}" for v in tr["value"]], textposition="inside")
        fig.update_layout(barmode="stack", title="Predicted class split (the professor's 90/10 question)", yaxis_range=[0, 100])
        with c1:
            show(events(fig, selected_time), 400, pct=True)
        sp = metric_slice("output", "split_p_value")
        sp = sp[sp["ts"] <= selected_time]
        with c2:
            if len(sp):
                fig = go.Figure(go.Scatter(x=sp["ts"], y=sp["value"].clip(lower=1e-5), mode="lines+markers",
                                           line=dict(color=PURPLE, width=3),
                                           marker=dict(size=9, color=np.where(sp["value"] < 0.01, PINK, PURPLE)),
                                           hovertemplate="%{x|%b %Y}<br>p = %{y:.2g}<extra></extra>"))
                fig.add_hrect(y0=1e-5, y1=0.01, fillcolor=PINK, opacity=.10, line_width=0,
                              annotation_text="shift detected (p < 0.01)", annotation_font_color=PINK)
                fig.update_layout(title="Is the split different from 2019? (χ² p-value)", yaxis_type="log", yaxis_range=[-5, 0])
                show(events(fig, selected_time), 400)

        available = [m for m in ["expected_positive_rate", "near_threshold", "score_psi", "mean_score",
                                 "mean_confidence_margin", "score_p90"] if not metric_slice("output", m).empty]
        selected = st.selectbox("More prediction signals", available, format_func=lambda v: NAMES.get(v, v).capitalize())
        s = metric_slice("output", selected)
        s = s[s["ts"] <= selected_time]
        fig = go.Figure(go.Scatter(x=s["ts"], y=s["value"], mode="lines+markers", line=dict(color=CYAN, width=3),
                                   marker=dict(size=9, color=np.where(s["alert"] == 1, PINK, CYAN)),
                                   customdata=s[["ref_mean", "alert"]].to_numpy(),
                                   hovertemplate="%{x|%b %Y}<br>Current: %{y:.3f}<br>2019 reference: %{customdata[0]:.3f}"
                                                 "<br>Alert: %{customdata[1]}<extra></extra>"))
        band(fig, s)
        fig.update_layout(title=NAMES.get(selected, selected).capitalize(), yaxis_title="Signal value")
        show(events(fig, selected_time), 380)
        st.caption("Pink markers = outside the 2019 normal range. These signals use inputs and predictions only, "
                   "never 2020 true labels.")

# ================================================================= performance
with p_perf:
    st.subheader("Estimated performance versus delayed ground truth")
    if mon is None:
        st.info("Add monitoring_metrics.csv for estimated and realized model performance.")
    else:
        opts = sorted(set(mon.loc[mon["category"] == "performance_realized", "metric"]) - {"positive_rate"},
                      key=["precision", "recall", "f1", "pr_auc", "roc_auc"].index)
        label = st.selectbox("Evaluation metric", opts, format_func=lambda x: x.upper().replace("_", "-"))
        est = metric_slice("performance_estimated", label)
        real = metric_slice("performance_realized", label)
        est, real = est[est["ts"] <= selected_time], real[real["ts"] <= selected_time]
        known = real[real["available_at"] <= selected_time]
        fig = go.Figure()
        unknown = sorted(set(real["ts"]) - set(known["ts"]))
        if unknown:
            fig.add_vrect(x0=unknown[0] - pd.Timedelta(days=15), x1=selected_time + pd.Timedelta(days=15),
                          fillcolor=AMBER, opacity=.08, line_width=0, annotation_text="labels not yet known",
                          annotation_font_color=AMBER, annotation_position="top left")
        band(fig, real)
        if not est.empty:
            fig.add_scatter(x=est["ts"], y=est["value"], mode="lines+markers", name="Estimated (no labels)",
                            line=dict(color=PURPLE, width=3), hovertemplate="%{x|%b %Y}<br>Estimated %{y:.3f}<extra></extra>")
        else:
            st.caption(f"No label-free estimate is stored for {label.upper()}; showing realized values only.")
        if not known.empty:
            fig.add_scatter(x=known["ts"], y=known["value"], mode="lines+markers", name="Realized (labels arrived)",
                            line=dict(color=GREEN, width=3), customdata=known["available_at"].dt.strftime("%d %b %Y"),
                            hovertemplate="Window %{x|%b %Y}<br>Realized %{y:.3f}<br>Known on: %{customdata}<extra></extra>")
        if hindsight:
            hidden = real[real["available_at"] > selected_time]
            if not hidden.empty:
                fig.add_scatter(x=hidden["ts"], y=hidden["value"], mode="lines+markers", name="🔮 Hindsight only",
                                line=dict(color=PINK, dash="dot", width=2))
        fig.update_layout(title=f"{label.upper().replace('_', '-')} · estimated vs observed", yaxis_range=[0, 1])
        show(events(fig), 470)
        hidden_bad = real[(real["available_at"] > selected_time) & (real["alert"] == 1)]
        if hindsight and len(hidden_bad):
            r = hidden_bad.iloc[0]
            st.warning(f"🔮 Hindsight: the {r['ts']:%b %Y} window's {label} is **{r['value']:.2f}** (normal ≥ {r['lower']:.2f}), "
                       f"but monitoring cannot see this until **{r['available_at']:%d %b %Y}**.")
        cal = real[["ts", "available_at"]].copy()
        cal["status"] = np.where(cal["available_at"] <= selected_time, "✅ known", "⏳ waiting")
        with st.expander("Label arrival calendar"):
            st.dataframe(cal.rename(columns={"ts": "window", "available_at": "labels known on"}), hide_index=True,
                         width="stretch", column_config={"window": st.column_config.DateColumn(format="MMM YYYY"),
                                                         "labels known on": st.column_config.DateColumn(format="DD MMM YYYY")})
        st.caption("Estimated metrics assume calibration holds, which fails under concept drift (Q1 2020).")

        if MODEL and MODEL.get("uncertainty"):
            with st.expander("How sure are we? Bootstrap 95% intervals (notebook Step 11)"):
                st.dataframe(pd.DataFrame(MODEL["uncertainty"]), hide_index=True, width="stretch", column_config={
                    "PR-AUC": st.column_config.NumberColumn(format="%.3f"),
                    "Precision": st.column_config.NumberColumn(format="%.3f")})
                st.caption("Only ~20–30 high spenders per 2020 quarter, so intervals are wide — but Q1 2020 "
                           "still sits clearly below 2019.")

        if MODEL and MODEL.get("remediation"):
            st.divider()
            st.markdown("#### 🛠️ Remediation · what should we have done? (notebook Step 10)")
            st.caption("Each fix may only use labels that existed on its deployment date.")
            rem = pd.DataFrame(MODEL["remediation"])
            dep = st.radio("Deployment", list(dict.fromkeys(rem["Deployment"])), horizontal=True)
            g = rem[rem["Deployment"] == dep]
            fig = go.Figure()
            for m, colr in [("ROC-AUC", PURPLE), ("PR-AUC", CYAN), ("F1", PINK)]:
                fig.add_bar(y=g["Option"], x=g[m], name=m, orientation="h", marker_color=colr,
                            text=[f"{v:.3f}" for v in g[m]], textposition="outside")
            fig.update_layout(barmode="group", title=f"{dep}: options compared", xaxis_range=[0, 1.08],
                              yaxis_autorange="reversed", margin=dict(l=260))
            show(fig, 440)
            keep, best = g.iloc[0], g.loc[g["PR-AUC"].idxmax()]
            st.success(f"Best on PR-AUC: **{best['Option']}** — ROC-AUC {keep['ROC-AUC']:.3f} → {best['ROC-AUC']:.3f}, "
                       f"PR-AUC {keep['PR-AUC']:.3f} → {best['PR-AUC']:.3f}, F1 {keep['F1']:.3f} → {best['F1']:.3f}.")
            st.caption("Prior-shift recalibration only rescales probabilities, so ranking (ROC-AUC, PR-AUC) cannot change; "
                       "retraining is the fix that changes what the model learned.")

# ===================================================================== alerts
with p_alert:
    st.subheader(f"Alerts knowable through {selected_time:%d %b %Y}")
    if mon is None:
        st.info("Add monitoring_metrics.csv to view historical alert records.")
    else:
        present = sorted(mon.loc[mon["alert"] == 1, "category"].unique())
        chosen = st.multiselect("Filter alert categories", present, default=[c for c in present if c in LABEL_FREE] or present)
        alerts = knowable(mon[(mon["category"].isin(chosen)) & (mon["alert"] == 1) & (mon["ts"].dt.year == 2020)],
                          selected_time).sort_values("ts", ascending=False).copy()
        alerts["description"] = alerts.apply(alert_label, axis=1)
        st.metric("Visible alerts", len(alerts))
        cols = [c for c in ["ts", "available_at", "category", "description", "value", "lower", "upper"] if c in alerts]
        st.dataframe(alerts[cols], width="stretch", hide_index=True, column_config={
            "ts": st.column_config.DateColumn("window", format="MMM YYYY"),
            "available_at": st.column_config.DateColumn("known on", format="DD MMM YYYY"),
            "value": st.column_config.NumberColumn(format="%.4f"),
            "lower": st.column_config.NumberColumn(format="%.3f"), "upper": st.column_config.NumberColumn(format="%.3f")})
        st.download_button("⬇ Download alerts CSV", alerts[cols].to_csv(index=False).encode("utf-8"),
                           file_name="ces_monitoring_alerts.csv", mime="text/csv")
        st.caption("Alerts are research thresholds, not confirmed business-impact events.")

# ==================================================================== methods
REMEDIATION_TEXT = "Retraining as labels arrive is the remedy (notebook Step 10)."
if MODEL and MODEL.get("remediation"):
    _r = pd.DataFrame(MODEL["remediation"])
    _g = _r[_r["Deployment"] == _r["Deployment"].iloc[0]]
    _k, _b = _g.iloc[0], _g.loc[_g["ROC-AUC"].idxmax()]
    REMEDIATION_TEXT = (f"{_r['Deployment'].iloc[0]}: '{_b['Option'][3:]}' lifted ROC-AUC "
                        f"{_k['ROC-AUC']:.3f} → {_b['ROC-AUC']:.3f} (notebook Step 10).")

with p_method:
    st.subheader("How the monitoring works")
    st.markdown("Each month the monitor checks the **latest three months** of households (~520) against the **2019 "
                "reference year**, using only what would be known on that date.")
    for title, body in [
        ("📏 Population Stability Index (PSI)", "Splits 2019 values into 10 equal bins and checks what share of the current "
         "window falls in each. < 0.10 stable · 0.10–0.20 moderate · ≥ 0.20 major drift."),
        ("🧪 KS and χ² tests", "Ask whether a shift is real or chance. KS compares numeric distributions; χ² compares counts "
         "(regions, or the predicted 0/1 split). p < 0.01 ⇒ alert."),
        ("🎯 Prediction drift", "We always know what we predicted. In 2019 the model flagged ~12.5% of households; a "
         "significant change in that split is a label-free sign that the world changed."),
        ("🔍 Estimated performance (CBPE)", "With calibrated scores, the mean score of targeted households is the expected "
         "precision. It needs no labels but assumes the score→outcome link holds, which is exactly what broke in Q1 2020."),
        ("⏳ Delayed labels", "A household scored in January is labelled by its April–June spending, so its label exists on 30 June."),
        ("📌 Key findings", "Q1 2020: silent concept drift (inputs normal, precision 0.15). Q2–Q3: loud covariate drift in "
         "Food-Away (PSI ≈ 0.32) and the predicted split moved ~88/12 → ~93/7. " + REMEDIATION_TEXT),
        ("⚠️ Limitations", "Only ~20–30 high spenders per 2020 quarter (wide intervals); trailing windows overlap, so the "
         "±3σ bands are approximate; the threshold maximises F1 rather than business cost; Q4 2020 covers Oct–Nov only.")]:
        with st.expander(title):
            st.markdown(body)

st.divider()
st.caption(f"CES COVID-19 Drift Observatory · historical simulation, not a live production model · data: {Path(raw_path).name}"
           + (f", {Path(mon_path).name}" if mon_path else ""))

# ===================================================================== replay
if ss.get("playing") and monitor_dates:
    i = monitor_dates.index(selected_time)
    if i + 1 < len(monitor_dates):
        time.sleep(speed)
        ss["pending"] = monitor_dates[i + 1]
        st.rerun()
    else:
        ss["playing"] = False
