"""
AQI Mission Control — Deterministic Research Intelligence UI Panel
Reads 12-section JSON briefings from observations/diligence_reports/,
weekly governance audit from research_edge_audit.json, and temporal memory /
hypothesis lifecycles (read-only) from aqi_intelligence.db,
with automatic Google Sheets fallback for Streamlit Cloud.
"""

import os
import re
import math
import json
import sqlite3
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import gspread


@st.cache_data(ttl=60)
def _load_briefings(diligence_dir: str) -> Dict[str, Dict[str, Any]]:
    """Loads *_briefing.json from local disk first, falling back to Google Sheets (Angel_Bot_Logs)."""
    briefings: Dict[str, Dict[str, Any]] = {}

    # 1. Primary: Local VPS Disk (when running inside Docker aqi_dashboard)
    if os.path.isdir(diligence_dir):
        for fname in os.listdir(diligence_dir):
            if not fname.endswith("_briefing.json"):
                continue
            fpath = os.path.join(diligence_dir, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                ticker = str(data.get("ticker") or fname.replace("_briefing.json", "")).upper()
                briefings[ticker] = data
            except Exception:
                continue

    # 2. Secondary: Google Sheets Bridge (Streamlit Cloud)
    if not briefings:
        try:
            credentials = st.secrets["gcp_service_account"]
            gc = gspread.service_account_from_dict(credentials)
            sh = gc.open("Angel_Bot_Logs")
            ws = sh.worksheet("Research_Briefings")
            rows = ws.get_all_records()
            for r in rows:
                raw_json = r.get("Briefing_JSON")
                if not raw_json:
                    continue
                data = json.loads(raw_json)
                ticker = str(data.get("ticker") or r.get("Ticker", "")).upper()
                if ticker:
                    briefings[ticker] = data
        except Exception:
            pass

    return dict(
        sorted(
            briefings.items(),
            key=lambda kv: str(kv[1].get("generated_at_utc", "")),
            reverse=True,
        )
    )


@st.cache_data(ttl=60)
def _load_edge_audit(diligence_dir: str) -> Optional[Dict[str, Any]]:
    """Loads the weekly Stage 1 -> Stage 2 audit report if present."""
    audit_path = os.path.join(diligence_dir, "research_edge_audit.json")
    if not os.path.exists(audit_path):
        return None
    try:
        with open(audit_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


@st.cache_data(ttl=30)
def _load_sqlite_memory(db_path: str) -> tuple:
    """Reads assessment history and hypothesis ledger in read-only mode (zero lock contention)."""
    if not db_path or not os.path.exists(db_path):
        return pd.DataFrame(), pd.DataFrame()

    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=3)
        df_assess = pd.read_sql_query(
            """
            SELECT ticker, assessed_at_utc, quant_direction, quantamental_alignment,
                   macro_regime, vix_latest, latest_close, overall_confidence,
                   contradiction_count, primary_catalyst
            FROM assessments
            ORDER BY assessed_at_utc DESC
            LIMIT 200
            """,
            conn,
        )
        try:
            df_hyps = pd.read_sql_query(
                """
                SELECT hypothesis_id, ticker, created_at_utc, expires_at_utc,
                       expected_direction, baseline_price, COALESCE(hurdle_pct, 5.0) AS hurdle_pct,
                       confidence, status, resolution_note, resolved_at_utc, description
                FROM hypotheses
                ORDER BY created_at_utc DESC
                LIMIT 200
                """,
                conn,
            )
        except Exception:
            df_hyps = pd.read_sql_query(
                """
                SELECT hypothesis_id, ticker, created_at_utc, expires_at_utc,
                       expected_direction, baseline_price, confidence, status,
                       resolution_note, resolved_at_utc, description
                FROM hypotheses
                ORDER BY created_at_utc DESC
                LIMIT 200
                """,
                conn,
            )
        conn.close()
        return df_assess, df_hyps
    except Exception:
        return pd.DataFrame(), pd.DataFrame()


def _extract_feed_counts(b: Dict[str, Any]) -> Tuple[int, int]:
    """Resolves active/total feed counts across Phase 1 & Phase 2 schema variants."""
    sec = b.get("sections", {})
    ev_reg = sec.get("12_evidence_register", {}) or {}
    qc_blk = ev_reg.get("quality_control", {}) or {}

    if "available_sources" in qc_blk and "total_sources" in qc_blk:
        return int(qc_blk["available_sources"]), int(qc_blk["total_sources"])
    if "ok_sources" in qc_blk and "total_sources" in qc_blk:
        return int(qc_blk["ok_sources"]), int(qc_blk["total_sources"])

    for key in ("source_statuses", "source_summary", "sources"):
        src_map = qc_blk.get(key) or ev_reg.get(key)
        if isinstance(src_map, dict) and src_map:
            total = len(src_map)
            ok = sum(
                1 for v in src_map.values()
                if (isinstance(v, str) and v.lower() == "ok")
                or (isinstance(v, dict) and str(v.get("status", "")).lower() == "ok")
            )
            return ok, total

    grade = str(qc_blk.get("quality_grade", "")).upper()
    total = 5
    lims = qc_blk.get("limitations", []) or []
    error_feeds = sum(
        1 for lim in lims
        if " is error:" in str(lim).lower() or " is unavailable:" in str(lim).lower()
    )
    if error_feeds > 0:
        return max(0, total - error_feeds), total
    if grade in ("VERIFIED_COMPLETE", "HIGH_CONFIDENCE"):
        return 5, 5
    if grade == "DEGRADED_PARTIAL":
        return 4, 5
    return 3, 5


def _extract_price_and_target(b: Dict[str, Any]) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    """Extracts (latest_close, return_1d_pct, target_mean_price, revenue_growth_decimal)."""
    sec = b.get("sections", {})
    ev_reg = sec.get("12_evidence_register", {}) or {}
    price_blk = ev_reg.get("price_metrics") or ev_reg.get("price_action") or {}
    fund_blk = ev_reg.get("fundamentals", {}) or {}

    close_px = price_blk.get("latest_close") or price_blk.get("close")
    ret_1d = price_blk.get("return_1d_pct")
    target_px = fund_blk.get("target_mean_price")

    rev_growth = None
    if fund_blk.get("revenue_growth_pct") is not None:
        rev_growth = float(fund_blk["revenue_growth_pct"]) / 100.0
    elif fund_blk.get("revenue_growth") is not None:
        rev_growth = float(fund_blk["revenue_growth"])

    sec2 = str(sec.get("2_material_developments", ""))
    sec5 = str(sec.get("5_corporate_intelligence", ""))

    if close_px is None:
        m_px = re.search(r"closed at \$([0-9]+(?:\.[0-9]+)?)", sec2)
        if m_px:
            close_px = float(m_px.group(1))
    if ret_1d is None:
        m_r1 = re.search(r"\(([+-]?[0-9]+(?:\.[0-9]+)?)%\s*1D", sec2)
        if m_r1:
            ret_1d = float(m_r1.group(1))
    if target_px is None:
        m_tgt = re.search(r"mean price target of \$([0-9]+(?:\.[0-9]+)?)", sec5)
        if m_tgt:
            target_px = float(m_tgt.group(1))
    if rev_growth is None:
        m_rev = re.search(r"revenue growth at ([+-]?[0-9]+(?:\.[0-9]+)?)%", sec5)
        if m_rev:
            rev_growth = float(m_rev.group(1)) / 100.0

    return (
        float(close_px) if close_px is not None else None,
        float(ret_1d) if ret_1d is not None else None,
        float(target_px) if target_px is not None else None,
        float(rev_growth) if rev_growth is not None else None,
    )


def _compute_display_hurdle_pct(b: Dict[str, Any]) -> float:
    """Returns volatility-scaled hurdle_pct from active hypotheses or 20D realized volatility."""
    sec = b.get("sections", {})
    hyps = sec.get("6_emerging_risks_and_hypotheses", []) or []
    if hyps and hyps[0].get("hurdle_pct") is not None:
        return float(hyps[0]["hurdle_pct"])
    pm = (sec.get("12_evidence_register", {}) or {}).get("price_metrics", {}) or {}
    vol_20d = pm.get("vol_20d_pct")
    if vol_20d is not None:
        try:
            return round(max(3.0, min(15.0, 1.5 * float(vol_20d) * math.sqrt(5.0))), 1)
        except Exception:
            pass
    return 5.0


def _alignment_badge_html(alignment: str) -> str:
    align = str(alignment).upper()
    if align == "ALIGNED":
        bg, fg, label = "#00ff41", "#111111", "ALIGNED (Story Backs Signal)"
    elif align == "CONFLICTING":
        bg, fg, label = "#ff4b4b", "#ffffff", "CONFLICTING (Headwinds Detected)"
    elif align == "INSUFFICIENT_EVIDENCE":
        bg, fg, label = "#6c757d", "#ffffff", "LIMITED DATA"
    else:
        bg, fg, label = "#ffb000", "#111111", align
    return (
        f"<span style='background-color:{bg}; color:{fg}; padding:4px 10px; "
        f"border-radius:4px; font-weight:bold; font-size:0.85em;'>{label}</span>"
    )


def _build_plain_english_thesis(ticker: str, b: Dict[str, Any]) -> Dict[str, str]:
    """Translates raw quantitative + fundamental + universe fields into a plain-English narrative."""
    sec = b.get("sections", {})
    ev_reg = sec.get("12_evidence_register", {}) or {}
    macro_blk = ev_reg.get("macro", {}) or {}
    pm_blk = ev_reg.get("price_metrics", {}) or {}
    univ_blk = ev_reg.get("universe", {}) or {}
    fund_blk = ev_reg.get("fundamentals", {}) or {}
    contras = sec.get("7_contradictory_evidence", [])

    direction = str(b.get("quant_direction", "NEUTRAL")).upper()
    alignment = str(b.get("quantamental_alignment", "NEUTRAL")).upper()
    catalyst = str(b.get("primary_catalyst", "No major single catalyst")).strip()

    close_px, ret_1d, target_px, rev_growth = _extract_price_and_target(b)
    vix_regime = str(macro_blk.get("regime", "NORMAL")).title()

    action_phrase = (
        "BUY (Go Long)" if direction == "BULLISH"
        else ("SELL / SHORT" if direction == "BEARISH" else "HOLD / MONITOR")
    )

    parts = []
    if close_px is not None:
        z_str = f", {pm_blk['return_1d_zscore']:+.2f}σ" if pm_blk.get("return_1d_zscore") is not None else ""
        move_str = f" (after a {ret_1d:+.1f}%{z_str} daily move)" if ret_1d is not None else ""
        parts.append(f"Current posture for **{ticker}** is **{action_phrase}** at **${close_px:.2f}**{move_str}.")
    else:
        parts.append(f"Current posture for **{ticker}** is **{action_phrase}**.")

    if alignment == "ALIGNED":
        parts.append("Real-world company data and market trends **agree** with this trade.")
    elif alignment == "CONFLICTING":
        parts.append(f"However, real-world evidence shows **{len(contras)} conflict(s)** against this direction—treat with caution.")
    else:
        parts.append("Real-world catalysts are currently quiet or mixed.")

    highlights = []
    if catalyst and "no major" not in catalyst.lower():
        highlights.append(f"**Key Driver:** {catalyst}")
    if univ_blk.get("available"):
        highlights.append(f"**Universe Rank:** #{univ_blk.get('rs_rank_20d')}/{univ_blk.get('universe_size')}")
    if pm_blk.get("rs_20d_vs_spy_pct") is not None:
        highlights.append(f"**20D vs SPY:** {pm_blk['rs_20d_vs_spy_pct']:+.1f}%")
    if pm_blk.get("realized_beta_60d") is not None:
        highlights.append(f"**60D Beta:** {pm_blk['realized_beta_60d']:.2f}")
    if fund_blk.get("short_percent_of_float_pct") is not None:
        highlights.append(f"**Short Float:** {fund_blk['short_percent_of_float_pct']:.1f}%")
    if rev_growth is not None:
        highlights.append(f"**Rev Growth:** {rev_growth * 100:+.1f}%")
    if close_px and target_px:
        upside = ((target_px - close_px) / close_px) * 100.0
        highlights.append(f"**Wall St. Target:** ${target_px:.2f} ({upside:+.1f}%)")
    highlights.append(f"**VIX Regime:** {vix_regime}")

    if alignment == "ALIGNED":
        verdict_color = "#00ff41"
        verdict_title = "🟢 Bottom Line: Fundamental Tailwinds Confirm AI Signal"
    elif alignment == "CONFLICTING":
        verdict_color = "#ff4b4b"
        verdict_title = "🔴 Bottom Line: Fundamental Red Flags — Verify Before Sizing Up"
    else:
        verdict_color = "#ffb000"
        verdict_title = "🟡 Bottom Line: Technical / Quant-Driven Setup (Quiet News Cycle)"

    return {
        "color": verdict_color,
        "title": verdict_title,
        "story": " ".join(parts),
        "bullets": " &nbsp;&bull;&nbsp; ".join(highlights),
    }


def _render_price_target_chart(
    ticker: str,
    close_px: float,
    target_px: Optional[float],
    direction: str,
    hurdle_pct: float = 5.0,
) -> None:
    """Renders a horizontal price & volatility-scaled hurdle map."""
    is_bull = str(direction).upper() != "BEARISH"
    h_frac = hurdle_pct / 100.0
    confirm_px = close_px * (1.0 + h_frac if is_bull else 1.0 - h_frac)
    invalid_px = close_px * (1.0 - h_frac if is_bull else 1.0 + h_frac)

    points_x = [invalid_px, close_px, confirm_px]
    points_labels = [
        f"Vol Stop / Invalid<br>${invalid_px:.2f} (-{hurdle_pct:.1f}%)",
        f"Current Price<br>${close_px:.2f}",
        f"Vol Confirm<br>${confirm_px:.2f} (+{hurdle_pct:.1f}%)",
    ]
    points_colors = ["#ff4b4b", "#ffffff", "#00ff41"]

    if target_px and target_px > 0:
        upside = ((target_px - close_px) / close_px) * 100.0
        points_x.append(target_px)
        points_labels.append(f"Wall St. Target<br>${target_px:.2f} ({upside:+.1f}%)")
        points_colors.append("#569cd6")

    low_bound = min(points_x) * 0.96
    high_bound = max(points_x) * 1.04

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[low_bound, high_bound],
        y=[1, 1],
        mode="lines",
        line=dict(color="#444444", width=6),
        hoverinfo="skip",
        showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=points_x,
        y=[1] * len(points_x),
        mode="markers+text",
        text=points_labels,
        textposition=["bottom center", "top center", "bottom center", "top center"][:len(points_x)],
        textfont=dict(color="#e0e0e0", size=11),
        marker=dict(size=14, color=points_colors, line=dict(color="#111111", width=2)),
        hovertemplate="%{text}<extra></extra>",
        showlegend=False,
    ))
    fig.update_layout(
        title=dict(
            text=f"📍 {ticker} Price Map: Vol-Scaled Hurdle (±{hurdle_pct:.1f}%) vs. Analyst Target",
            font=dict(size=13, color="#cccccc"),
        ),
        height=165,
        margin=dict(l=15, r=15, t=35, b=25),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(range=[low_bound, high_bound], showgrid=False, zeroline=False, tickprefix="$", color="#9e9e9e"),
        yaxis=dict(range=[0.4, 1.6], visible=False),
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_universe_intelligence_panel(briefings: Dict[str, Dict[str, Any]]) -> None:
    """Renders the 12-Ticker Cross-Sectional Universe Intelligence table and 20D RS vs SPY bar chart."""
    st.markdown("### 🌐 Universe Intelligence (12-Ticker Cross-Sectional Rank & Risk)")
    st.caption(
        "Ranks all monitored tickers by 20-day return, compares relative strength vs. SPY, "
        "and flags 60-day correlation clusters, short-squeeze convexity, and imminent earnings."
    )

    rows = []
    for ticker, b in briefings.items():
        sec = b.get("sections", {})
        reg = sec.get("12_evidence_register", {}) or {}
        pm = reg.get("price_metrics", {}) or {}
        uv = reg.get("universe", {}) or {}
        fund = reg.get("fundamentals", {}) or {}
        rels = [r.get("id", "") for r in sec.get("8_event_and_relationship_intelligence", [])]
        contras = sec.get("7_contradictory_evidence", [])
        conf = float(sec.get("10_research_confidence", {}).get("overall_research_confidence", 0.0))

        top_peers = uv.get("top_correlated_peers", []) if uv.get("available") else []
        top_peer_str = (
            f"{top_peers[0]['ticker']} (r={top_peers[0]['corr_60d']:.2f})"
            if top_peers else "—"
        )

        flags = []
        if fund.get("earnings_imminent"):
            flags.append(f"📅 Earnings ({fund.get('days_to_earnings')}d)")
        if uv.get("crowding_risk"):
            flags.append("⚠️ Crowded")
        if uv.get("peer_divergence"):
            pdv = uv["peer_divergence"]
            flags.append(f"🔀 {pdv['spread_20d_pct']:+.1f}% vs {pdv['peer']}")
        if fund.get("short_percent_of_float_pct") is not None and float(fund["short_percent_of_float_pct"]) >= 15.0:
            flags.append(f"🩳 Short {fund['short_percent_of_float_pct']:.0f}%")

        clean_rels = ", ".join(r.replace("REL_", "") for r in rels) if rels else "—"

        rows.append({
            "_rank_sort": int(uv.get("rs_rank_20d")) if uv.get("rs_rank_20d") is not None else 999,
            "Rank": f"#{uv['rs_rank_20d']}/{uv['universe_size']}" if uv.get("rs_rank_20d") else "—",
            "Ticker": ticker,
            "20D Ret %": pm.get("return_20d_pct"),
            "20D RS vs SPY %": pm.get("rs_20d_vs_spy_pct"),
            "60D Beta": pm.get("realized_beta_60d"),
            "20D Vol %": pm.get("vol_20d_pct"),
            "Top Peer (60D)": top_peer_str,
            "Flags": " | ".join(flags) if flags else "Clear",
            "Conf": f"{conf:.0%}",
            "Red Flags": len(contras),
            "Active Relationships": clean_rels,
        })

    if not rows:
        return

    df_univ = pd.DataFrame(rows).sort_values("_rank_sort", ascending=True).drop(columns=["_rank_sort"])

    # Horizontal 20D Relative Strength vs SPY bar chart
    df_chart = df_univ.dropna(subset=["20D RS vs SPY %"]).sort_values("20D RS vs SPY %", ascending=True)
    if not df_chart.empty:
        colors = ["#00ff41" if v >= 0 else "#ff4b4b" for v in df_chart["20D RS vs SPY %"]]
        fig_rs = go.Figure(go.Bar(
            x=df_chart["20D RS vs SPY %"],
            y=df_chart["Ticker"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.1f}%" for v in df_chart["20D RS vs SPY %"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>20D RS vs SPY: %{x:+.2f}%<extra></extra>",
        ))
        fig_rs.add_vline(x=0, line_dash="dash", line_color="#ffffff", line_width=1)
        fig_rs.update_layout(
            title=dict(text="20-Day Relative Strength vs. SPY (%)", font=dict(size=13, color="#cccccc")),
            height=max(260, len(df_chart) * 26 + 60),
            margin=dict(l=10, r=45, t=35, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#cccccc"),
            xaxis=dict(title="Excess Return vs. SPY (%)", gridcolor="#333333", zeroline=False),
            yaxis=dict(showgrid=False),
        )
        st.plotly_chart(fig_rs, use_container_width=True)

    def _style_rs(val):
        if pd.isna(val):
            return ""
        return "color: #00ff41; font-weight: bold;" if float(val) >= 0 else "color: #ff4b4b;"

    styled_univ = df_univ.style.map(_style_rs, subset=["20D Ret %", "20D RS vs SPY %"]).format(
        {
            "20D Ret %": lambda v: f"{v:+.2f}%" if pd.notna(v) else "N/A",
            "20D RS vs SPY %": lambda v: f"{v:+.2f}%" if pd.notna(v) else "N/A",
            "60D Beta": lambda v: f"{v:.2f}" if pd.notna(v) else "N/A",
            "20D Vol %": lambda v: f"{v:.2f}%" if pd.notna(v) else "N/A",
        }
    )
    st.dataframe(styled_univ, use_container_width=True, hide_index=True)


def render_research_intelligence_panel(
    diligence_dir: str,
    db_path: str,
    monitored_tickers: Optional[List[str]] = None,
) -> None:
    """Renders the full Research Intelligence tab in AQI Mission Control."""
    st.subheader("📰 Research Intelligence & Universe Radar")
    st.caption(
        "Cross-checks AI signals against SEC EDGAR filings, financial news, Wall Street targets, "
        "FRED macro spreads (VIX, 10Y-2Y, HY OAS), and 12-ticker cross-sectional universe correlation."
    )

    with st.expander("📖 How to Read Every Panel & Verify Accuracy (Plain-English Guide)", expanded=False):
        st.markdown("""
#### 1. What Each Metric Means
- **AI Signal (`BULLISH` / `BEARISH`):** What your Quantum-PPO / STGNN model wants to trade (`GO_LONG` vs. `GO_SHORT`) based on price/volume features.
- **Real-World Fit (`ALIGNED` vs. `CONFLICTING`):**
  - **🟢 Aligned:** Company filings, revenue/margins, analyst targets, and macro regime support the AI's trade direction.
  - **🔴 Conflicting:** Real-world fundamentals, macro spreads, or headlines push against the AI's direction.
- **20D RS vs. SPY & Universe Rank:** Measures excess return over the S&P 500 and ranks all 12 tickers (`#1` strongest to `#12` weakest) to isolate idiosyncratic strength from broad market beta.
- **Vol-Scaled Hurdle (`±3% – ±15%`):** Hypothesis confirmation/falsification bands scale automatically to each stock's 20-day realized volatility instead of using a flat `±5%` threshold.

#### 2. How You Can Be Certain the Output Is Valid
- **Zero-LLM Deterministic Math:** Every figure comes directly from SEC EDGAR, FRED, Yahoo Finance, and Alpaca.
- **Weekly Governance Gate (`audit_research_edge.py`):** Every Sunday at 5:00 PM AEST, resolved hypotheses are audited for confirmation rate and Brier calibration before research verdicts can graduate from Stage 1 Advisory to Stage 2 live execution.
        """)

    briefings = _load_briefings(diligence_dir)
    edge_audit = _load_edge_audit(diligence_dir)
    active_db = db_path if os.path.exists(db_path) else ("/tmp/aqi_intelligence.db" if os.path.exists("/tmp/aqi_intelligence.db") else "")
    df_assess, df_hyps = _load_sqlite_memory(active_db)

    if not briefings:
        st.info(
            f"No deterministic briefings found in `{diligence_dir}` yet. "
            "Briefings appear automatically as soon as `aqi_research` or the 7:30 AM cron runs."
        )
        return

    # --- 1. FLEET-WIDE SUMMARY KPIs ---
    total_tracked = len(monitored_tickers) if monitored_tickers else len(briefings)
    n_researched = len(briefings)
    n_aligned = sum(1 for b in briefings.values() if b.get("quantamental_alignment") == "ALIGNED")
    n_conflicting = sum(1 for b in briefings.values() if b.get("quantamental_alignment") == "CONFLICTING")
    confs = [
        float(b.get("sections", {}).get("10_research_confidence", {}).get("overall_research_confidence", 0.0))
        for b in briefings.values()
    ]
    avg_conf = sum(confs) / len(confs) if confs else 0.0

    if not df_hyps.empty:
        open_hyps = int((df_hyps["status"] == "OPEN").sum())
    else:
        open_hyps = sum(
            len(b.get("sections", {}).get("6_emerging_risks_and_hypotheses", []))
            for b in briefings.values()
        )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Stocks Analyzed", f"{n_researched} / {total_tracked}")
    k2.metric("🟢 Story Aligned", f"{n_aligned}", "Thesis Backed")
    k3.metric(
        "🔴 Conflicting",
        f"{n_conflicting}",
        delta="Needs Caution" if n_conflicting > 0 else "All Clear",
        delta_color="inverse" if n_conflicting > 0 else "normal",
    )
    k4.metric("Avg Evidence Score", f"{avg_conf:.0%}")
    k5.metric("Active Predictions", f"{open_hyps}")

    # --- 1B. MACRO REGIME, SPREADS & GOVERNANCE STRIP ---
    latest_b = next(iter(briefings.values()))
    latest_reg = latest_b.get("sections", {}).get("12_evidence_register", {}) or {}
    macro_snap = latest_reg.get("macro", {}) or {}
    univ_snap = latest_reg.get("universe", {}) or {}

    m1, m2, m3, m4, m5 = st.columns(5)
    vix_val = macro_snap.get("vix_latest")
    vix_chg = macro_snap.get("vix_change_1d")
    m1.metric(
        "FRED VIXCLS",
        f"{vix_val:.2f}" if vix_val is not None else "N/A",
        f"{vix_chg:+.2f} d/d ({macro_snap.get('regime', 'N/A')})" if vix_chg is not None else macro_snap.get("regime", ""),
        delta_color="inverse" if (vix_val is not None and float(vix_val) >= 25.0) else "off",
    )

    yc_val = macro_snap.get("t10y2y_latest")
    m2.metric(
        "10Y–2Y Spread",
        f"{yc_val:+.2f}%" if yc_val is not None else "N/A",
        "INVERTED" if macro_snap.get("yield_curve_inverted") else ("Positive" if yc_val is not None else ""),
        delta_color="inverse" if macro_snap.get("yield_curve_inverted") else "normal",
    )

    hy_val = macro_snap.get("hy_oas_latest")
    m3.metric(
        "High-Yield OAS",
        f"{hy_val:.2f}%" if hy_val is not None else "N/A",
        "CREDIT STRESS" if macro_snap.get("credit_stress") else ("Contained" if hy_val is not None else ""),
        delta_color="inverse" if macro_snap.get("credit_stress") else "normal",
    )

    med_20d = univ_snap.get("universe_median_return_20d_pct")
    m4.metric(
        "Universe Median (20D)",
        f"{med_20d:+.2f}%" if med_20d is not None else "N/A",
        f"{univ_snap.get('universe_size', n_researched)} Tickers",
        delta_color="normal" if (med_20d is not None and med_20d >= 0) else "inverse",
    )

    if edge_audit:
        verdict = edge_audit.get("graduation_verdict", "STAGE_1_ADVISORY_ONLY")
        hm = edge_audit.get("hypothesis_metrics", {}) or {}
        resolved_n = hm.get("resolved_confirmed_or_falsified", 0)
        hit = hm.get("confirmation_rate")
        hit_str = f"Hit: {hit:.0%} ({resolved_n} res)" if hit is not None else f"{resolved_n}/30 resolved"
        m5.metric(
            "Governance Gate",
            "Stage 2 Ready" if "STAGE_2" in verdict else "Stage 1 Advisory",
            hit_str,
            delta_color="normal" if "STAGE_2" in verdict else "off",
        )
    else:
        m5.metric("Governance Gate", "Stage 1 Advisory", "Pending Sun Audit", delta_color="off")

    st.divider()

    # --- 2. 12-TICKER UNIVERSE INTELLIGENCE PANEL ---
    _render_universe_intelligence_panel(briefings)

    st.divider()

    # --- 3. FLEET QUANTAMENTAL OVERVIEW TABLE ---
    st.markdown("### 🧭 Fleet Overview (At-a-Glance Verdict)")
    matrix_rows = []
    for ticker, b in briefings.items():
        sec = b.get("sections", {})
        conf_blk = sec.get("10_research_confidence", {})
        ev_reg = sec.get("12_evidence_register", {}) or {}
        macro_blk = ev_reg.get("macro", {}) or {}
        contras = sec.get("7_contradictory_evidence", [])

        ok_sources, tot_sources = _extract_feed_counts(b)

        matrix_rows.append({
            "Ticker": ticker,
            "AI Signal": b.get("quant_direction", "N/A"),
            "Real-World Fit": b.get("quantamental_alignment", "N/A"),
            "Evidence Score": f"{float(conf_blk.get('overall_research_confidence', 0.0)):.0%}",
            "Feeds Live": f"{ok_sources}/{tot_sources}",
            "Red Flags": len(contras),
            "Market Mood": macro_blk.get("regime", "NORMAL"),
            "Main Story / Catalyst": b.get("primary_catalyst", ""),
            "Updated (UTC)": b.get("generated_at_utc", ""),
        })

    df_matrix = pd.DataFrame(matrix_rows)

    def _style_alignment(val):
        s = str(val).upper()
        if s == "ALIGNED":
            return "color: #00ff41; font-weight: bold;"
        if s == "CONFLICTING":
            return "color: #ff4b4b; font-weight: bold;"
        return "color: #ffb000; font-weight: bold;"

    styled_matrix = df_matrix.style.map(_style_alignment, subset=["Real-World Fit"])
    st.dataframe(styled_matrix, use_container_width=True, hide_index=True)

    st.divider()

    # --- 4. PLAIN-ENGLISH DOSSIER + TECHNICAL DEEP DIVE ---
    st.markdown("### 📋 Asset Briefing & Trade Playbook")
    ticker_options = sorted(briefings.keys())
    selected_ticker = st.selectbox("Choose a Stock to Inspect", ticker_options, index=0)

    b = briefings[selected_ticker]
    sec = b.get("sections", {})
    conf_blk = sec.get("10_research_confidence", {})
    ev_reg = sec.get("12_evidence_register", {}) or {}
    qc_blk = ev_reg.get("quality_control", {}) or {}
    contras = sec.get("7_contradictory_evidence", [])
    hyps = sec.get("6_emerging_risks_and_hypotheses", [])
    rels = sec.get("8_event_and_relationship_intelligence", [])
    delta_blk = sec.get("9_historical_comparison", {})
    priorities = sec.get("11_monitoring_priorities", [])

    # 4A. Plain-English Bottom Line Story Card
    thesis = _build_plain_english_thesis(selected_ticker, b)
    badge = _alignment_badge_html(b.get("quantamental_alignment", "N/A"))
    ok_src, tot_src = _extract_feed_counts(b)

    st.markdown(
        f"""
        <div style="background-color:#1e1e1e; border-left:6px solid {thesis['color']}; padding:18px; border-radius:8px; margin-bottom:14px;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <div>
                    <strong style="font-size:1.4em; color:#ffffff;">{selected_ticker}</strong>
                    &nbsp;&nbsp;{badge}
                    <span style="color:#cccccc; margin-left:10px; font-size:0.92em;">AI Intent: <strong>{b.get('quant_direction')}</strong></span>
                </div>
                <div style="color:#9e9e9e; font-size:0.85em;">
                    Data Coverage: <strong>{ok_src}/{tot_src} Feeds Live</strong> &bull; {b.get('generated_at_utc')}
                </div>
            </div>
            <div style="margin-top:12px; font-size:1.02em; font-weight:bold; color:{thesis['color']};">
                {thesis['title']}
            </div>
            <p style="margin:6px 0 10px 0; color:#e6e6e6; font-size:0.96em; line-height:1.55;">
                {thesis['story']}
            </p>
            <div style="background-color:#252526; padding:8px 12px; border-radius:5px; font-size:0.88em; color:#cccccc;">
                {thesis['bullets']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 4B. Visual Price & Vol-Scaled Hurdle Map
    close_px, _, target_px, _ = _extract_price_and_target(b)
    hurdle_pct = _compute_display_hurdle_pct(b)
    if close_px is not None and close_px > 0:
        _render_price_target_chart(
            selected_ticker,
            close_px,
            target_px,
            b.get("quant_direction", "BULLISH"),
            hurdle_pct=hurdle_pct,
        )

    # 4C. Surface Contradictions / Warnings Prominently
    if contras:
        st.markdown("#### ⚠️ Active Contradictions & Risk Flags")
        for c in contras:
            sev = c.get("severity", "LOW")
            msg = (
                f"**[{sev}] {c.get('contradiction')}**  \n"
                f"• **Supporting:** {c.get('supporting_evidence')}  \n"
                f"• **Opposing / Risk:** {c.get('opposing_evidence')}  \n"
                f"• **What Would Resolve It:** {c.get('required_information')}"
            )
            if sev == "HIGH":
                st.error(msg)
            elif sev == "MEDIUM":
                st.warning(msg)
            else:
                st.info(msg)

    # 4D. Actionable 7-Day Playbook
    st.markdown("#### 🎯 What to Watch Next (7-Day Playbook)")
    play_l, play_r = st.columns(2)
    with play_l:
        if hyps:
            for h in hyps:
                st.success(
                    f"**✅ Confirmation ({h.get('confidence', 0):.0%} conf | ±{h.get('hurdle_pct', hurdle_pct):.1f}% hurdle):**  \n"
                    f"{h.get('confirmation_requirements')}"
                )
                st.error(
                    f"**❌ Thesis Invalidation (Exit / Stand Down):**  \n"
                    f"{h.get('falsification_conditions')}"
                )
        else:
            st.info(
                "**Standard Technical Tracking:** No unusual news or filing catalyst triggered a 7-day event bet. "
                "The AI is trading pure price/volume patterns under standard stop-loss rules."
            )

    with play_r:
        st.markdown("**Key Monitoring Checklist:**")
        for p in priorities:
            st.markdown(f"- {p}")
        st.caption(f"🕒 **History Check:** {delta_blk.get('summary', 'First baseline snapshot recorded.')}")

    # 4E. 4 Underlying Evidence Pillars
    st.markdown("#### 🔍 The 4 Underlying Evidence Pillars")
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown(
            f"""
            <div style="background-color:#252526; padding:14px; border-radius:6px; margin-bottom:10px;">
                <strong style="color:#569cd6;">🗞️ News &amp; SEC Filings</strong>
                <p style="color:#cccccc; font-size:0.9em; margin:6px 0 12px 0;">{sec.get('2_material_developments', 'N/A')}</p>
                <strong style="color:#4ec9b0;">🌍 Broader Macro (VIX, Curve, Credit &amp; Cole Pulse)</strong>
                <p style="color:#cccccc; font-size:0.9em; margin:6px 0 0 0;">{sec.get('3_macroeconomic_intelligence', 'N/A')}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_r:
        st.markdown(
            f"""
            <div style="background-color:#252526; padding:14px; border-radius:6px; margin-bottom:10px;">
                <strong style="color:#dcdcaa;">📈 Price, Volatility, SPY RS &amp; Universe Peers</strong>
                <p style="color:#cccccc; font-size:0.9em; margin:6px 0 12px 0;">{sec.get('4_financial_market_intelligence', 'N/A')}</p>
                <strong style="color:#c586c0;">🏢 Company Health, Positioning &amp; Earnings</strong>
                <p style="color:#cccccc; font-size:0.9em; margin:6px 0 0 0;">{sec.get('5_corporate_intelligence', 'N/A')}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 4F. Collapsible Institutional Audit & Raw Telemetry
    with st.expander("🔬 Institutional Audit: Confidence Breakdown, Causal Links & Raw Evidence", expanded=False):
        st.markdown("**5-Axis Evidence Confidence Breakdown**")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Source Reliability", f"{conf_blk.get('source_quality', 0.0):.0%}")
        c2.metric("Evidence Depth", f"{conf_blk.get('evidence_strength', 0.0):.0%}")
        c3.metric("Signal Clarity", f"{conf_blk.get('classification_confidence', 0.0):.0%}")
        c4.metric("Causal Link Strength", f"{conf_blk.get('relationship_confidence', 0.0):.0%}")
        c5.metric(
            "Overall Score",
            f"{conf_blk.get('overall_research_confidence', 0.0):.3f}",
            conf_blk.get("sufficiency_label", ""),
        )

        if rels:
            st.markdown("**Causal Event-to-Price Links**")
            for r in rels:
                st.markdown(
                    f"- **{r.get('trigger_event')}** → {r.get('related_event')} "
                    f"`[{r.get('relationship_type')}, conf={r.get('confidence', 0):.2f}, {r.get('horizon')}]`"
                )

        events = ev_reg.get("events", [])
        if events:
            st.markdown("**Extracted Filings & Headlines**")
            df_ev = pd.DataFrame([
                {
                    "Source": e.get("source"),
                    "Date": e.get("publication_date"),
                    "Type": e.get("epistemic_status"),
                    "Impact": e.get("directional_impact"),
                    "Conf": f"{float(e.get('extraction_confidence', 0.0)):.0%}",
                    "Headline": e.get("headline"),
                }
                for e in events
            ])
            st.dataframe(df_ev, use_container_width=True, hide_index=True)

        raw_lims = qc_blk.get("limitations", []) + qc_blk.get("warnings", [])
        has_fresh_sec = any(
            str(e.get("source", "")).startswith("SEC") and float(e.get("freshness_hours") or 999) <= 72
            for e in events
        )
        clean_lims = [
            lim for lim in raw_lims
            if not (has_fresh_sec and "Stale item from SEC EDGAR" in lim)
        ]
        if clean_lims:
            st.markdown("**Data Feed Notices:**")
            for lim in clean_lims:
                st.caption(f"• {lim}")

    # 4G. Fleet Persistent Memory & Hypothesis Ledger
    with st.expander("🗄️ Fleet Prediction Tracker & Historical Memory", expanded=False):
        has_sqlite = not (df_hyps.empty and df_assess.empty)

        if has_sqlite:
            if not df_hyps.empty:
                st.markdown("**Tracked Fleet Predictions (Open / Confirmed / Falsified / Expired)**")
                hyp_cols = [
                    c for c in [
                        "ticker", "created_at_utc", "expected_direction", "baseline_price",
                        "hurdle_pct", "confidence", "status", "resolution_note", "description"
                    ] if c in df_hyps.columns
                ]
                st.dataframe(df_hyps[hyp_cols], use_container_width=True, hide_index=True)
            else:
                st.caption("No SQLite predictions recorded across the fleet yet.")

            if not df_assess.empty:
                t_hist = df_assess[df_assess["ticker"] == selected_ticker]
                if not t_hist.empty:
                    st.markdown(f"**Historical Assessment Snapshots ({selected_ticker})**")
                    st.dataframe(
                        t_hist[[
                            "assessed_at_utc", "quant_direction", "quantamental_alignment",
                            "overall_confidence", "contradiction_count", "macro_regime", "latest_close"
                        ]],
                        use_container_width=True,
                        hide_index=True,
                    )
        else:
            st.caption("☁️ Cloud Mode: Showing active predictions across all synced briefings (full history resides on VPS).")

            all_cloud_hyps = []
            for t_sym, b_item in briefings.items():
                b_sec = b_item.get("sections", {})
                for h in b_sec.get("6_emerging_risks_and_hypotheses", []):
                    all_cloud_hyps.append({
                        "Ticker": t_sym,
                        "Created (UTC)": b_item.get("generated_at_utc", "N/A"),
                        "Expires": h.get("expires_at_utc", h.get("horizon", "7d")),
                        "Direction": h.get("expected_direction", "N/A"),
                        "Hurdle": f"±{h.get('hurdle_pct', 5.0):.1f}%",
                        "Confidence": f"{float(h.get('confidence', 0.0)):.0%}",
                        "Status": h.get("status", "OPEN"),
                        "Prediction": h.get("description", ""),
                    })

            if all_cloud_hyps:
                st.markdown("**Active 7-Day Predictions (All Synced Stocks)**")
                st.dataframe(pd.DataFrame(all_cloud_hyps), use_container_width=True, hide_index=True)
            else:
                st.caption("No active 7-day event predictions across the fleet in the current cycle.")

    # Export / Download Controls
    st.markdown("#### 📥 Export Briefing Artifacts")
    d1, d2, d3 = st.columns(3)
    md_path = os.path.join(diligence_dir, f"{selected_ticker}_briefing.md")
    html_path = os.path.join(diligence_dir, f"{selected_ticker}_diligence.html")

    if os.path.exists(md_path):
        with open(md_path, "r", encoding="utf-8") as f:
            d1.download_button(
                f"📄 Download {selected_ticker} Markdown",
                f.read(),
                file_name=f"{selected_ticker}_briefing.md",
                mime="text/markdown",
            )
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            d2.download_button(
                f"🌐 Download {selected_ticker} HTML",
                f.read(),
                file_name=f"{selected_ticker}_diligence.html",
                mime="text/html",
            )
    d3.download_button(
        f"🧾 Download {selected_ticker} JSON",
        json.dumps(b, indent=2),
        file_name=f"{selected_ticker}_briefing.json",
        mime="application/json",
    )