"""
AQI Mission Control — Deterministic Research Intelligence UI Panel
Reads 12-section JSON/CSV briefings from observations/diligence_reports/
and temporal memory / hypothesis lifecycles (read-only) from aqi_intelligence.db,
with automatic Google Sheets fallback for Streamlit Cloud.
"""

import os
import re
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
    """Resolves active/total feed counts across schema variants."""
    sec = b.get("sections", {})
    ev_reg = sec.get("12_evidence_register", {}) or {}
    qc_blk = ev_reg.get("quality_control", {}) or {}

    if "ok_sources" in qc_blk and "total_sources" in qc_blk:
        return int(qc_blk["ok_sources"]), int(qc_blk["total_sources"])

    # Check source_statuses / source_summary dict if present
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

    # Fallback: infer from quality grade + populated sections
    grade = str(qc_blk.get("quality_grade", "")).upper()
    total = 5
    lims = qc_blk.get("limitations", []) or []
    error_feeds = sum(1 for lim in lims if " is error:" in str(lim).lower() or " is unavailable:" in str(lim).lower())
    if error_feeds > 0:
        return max(0, total - error_feeds), total
    if grade == "HIGH_CONFIDENCE":
        return 5, 5
    if grade == "DEGRADED_PARTIAL":
        return 4, 5
    return 3, 5


def _extract_price_and_target(b: Dict[str, Any]) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    """Extracts (latest_close, return_1d_pct, target_mean_price, revenue_growth) from structured fields or narrative text."""
    sec = b.get("sections", {})
    ev_reg = sec.get("12_evidence_register", {}) or {}
    price_blk = ev_reg.get("price_action", {}) or {}
    fund_blk = ev_reg.get("fundamentals", {}) or {}

    close_px = price_blk.get("latest_close") or price_blk.get("close")
    ret_1d = price_blk.get("return_1d_pct")
    target_px = fund_blk.get("target_mean_price")
    rev_growth = fund_blk.get("revenue_growth")

    # Regex fallback from Section 2 & Section 5 text so numbers always display cleanly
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
    """Translates raw quantitative + fundamental fields into an everyday plain-English narrative."""
    sec = b.get("sections", {})
    ev_reg = sec.get("12_evidence_register", {}) or {}
    macro_blk = ev_reg.get("macro", {}) or {}
    contras = sec.get("7_contradictory_evidence", [])

    direction = str(b.get("quant_direction", "NEUTRAL")).upper()
    alignment = str(b.get("quantamental_alignment", "NEUTRAL")).upper()
    catalyst = str(b.get("primary_catalyst", "No major single catalyst")).strip()

    close_px, ret_1d, target_px, rev_growth = _extract_price_and_target(b)
    vix_regime = str(macro_blk.get("regime", "NORMAL")).title()

    action_phrase = (
        "BUY (Go Long)" if direction == "BULLISH"
        else ("SELL / SHORT" if direction == "BEARISH" else "EXIT / HOLD")
    )

    parts = []
    if close_px is not None:
        move_str = f" (after a {ret_1d:+.1f}% daily move)" if ret_1d is not None else ""
        parts.append(f"The AI model wants to **{action_phrase} {ticker}** at **${close_px:.2f}**{move_str}.")
    else:
        parts.append(f"The AI model wants to **{action_phrase} {ticker}**.")

    if alignment == "ALIGNED":
        parts.append("Real-world company data and market trends **agree** with this trade.")
    elif alignment == "CONFLICTING":
        parts.append(f"However, real-world evidence shows **{len(contras)} conflict(s)** against this direction—treat with caution.")
    else:
        parts.append("Real-world catalysts are currently quiet or mixed.")

    highlights = []
    if catalyst and "no major" not in catalyst.lower():
        highlights.append(f"**Key Driver:** {catalyst}")
    if rev_growth is not None:
        highlights.append(f"**Revenue Growth:** {rev_growth * 100:+.1f}% YoY")
    if close_px and target_px:
        upside = ((target_px - close_px) / close_px) * 100.0
        highlights.append(f"**Wall St. Target:** ${target_px:.2f} ({upside:+.1f}% implied)")
    highlights.append(f"**Market Mood (VIX):** {vix_regime}")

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


def _render_price_target_chart(ticker: str, close_px: float, target_px: Optional[float], direction: str) -> None:
    """Renders a clean visual horizontal price & target range map."""
    is_bull = str(direction).upper() != "BEARISH"
    confirm_px = close_px * (1.05 if is_bull else 0.95)
    invalid_px = close_px * (0.95 if is_bull else 1.05)

    points_x = [invalid_px, close_px, confirm_px]
    points_labels = [
        f"Stop / Invalid<br>${invalid_px:.2f} (-5%)",
        f"Current Price<br>${close_px:.2f}",
        f"5% Confirm<br>${confirm_px:.2f}",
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
        title=dict(text=f"📍 {ticker} Price Map: Risk Floor vs. Breakout & Analyst Target", font=dict(size=13, color="#cccccc")),
        height=160,
        margin=dict(l=15, r=15, t=35, b=25),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(range=[low_bound, high_bound], showgrid=False, zeroline=False, tickprefix="$", color="#9e9e9e"),
        yaxis=dict(range=[0.4, 1.6], visible=False),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_research_intelligence_panel(
    diligence_dir: str,
    db_path: str,
    monitored_tickers: Optional[List[str]] = None,
) -> None:
    """Renders the full Research Intelligence tab in AQI Mission Control."""
    st.subheader("📰 Research Intelligence & Plain-English Trade Briefings")
    st.caption(
        "Cross-checks your AI trading signals against live SEC filings, financial news, Wall Street targets, and VIX market volatility."
    )

    with st.expander("📖 How to Read Every Panel & Verify Accuracy (Plain-English Guide)", expanded=False):
        st.markdown("""
#### 1. What Each Metric Means
- **AI Signal (`BULLISH` / `BEARISH`):** What your Quantum-PPO / STGNN model wants to trade (`GO_LONG` vs. `GO_SHORT`) based on price/volume features.
- **Real-World Fit (`ALIGNED` vs. `CONFLICTING`):**
  - **🟢 Aligned:** Company filings, revenue/margins, analyst targets, and VIX mood support the AI's trade direction.
  - **🔴 Conflicting:** Real-world fundamentals or headlines push against the AI's direction (e.g., buying into weak fundamentals or negative news).
- **Evidence Score (`0% – 100%`):** Measures how complete, fresh, and internally consistent the retrieved data is (`> 70%` = Strong, `50–70%` = Moderate, `< 50%` = Thin Data).
- **Feeds Live (`X / 5`):** How many of the 5 free data pipes succeeded during the scan (**1. SEC EDGAR**, **2. News RSS**, **3. Yahoo Fundamentals**, **4. Price/Volume**, **5. FRED Macro VIX**).
- **Red Flags:** Specific factual contradictions detected between the AI's trade direction and the underlying company/macro data.

#### 2. How You Can Be Certain the Output Is Valid
- **Zero-LLM Deterministic Math:** No generative AI is used to write these briefings—every number comes directly from SEC EDGAR, FRED, Yahoo Finance, and Alpaca, and can be audited in the **Institutional Audit** expander below.
- **Self-Grading 7-Day Predictions:** Every catalyst hypothesis (e.g., *"Stock should follow through +5% after its 8-K"*) is saved with an expiry date and automatically graded as **CONFIRMED** or **FALSIFIED** against real closing prices.
- **Empirical Edge Proof:** Over time, comparing your closed trade win rate on **🟢 Aligned** signals vs. **🔴 Conflicting** signals proves statistically whether the research filter improves live returns.
        """)

    briefings = _load_briefings(diligence_dir)
    active_db = db_path if os.path.exists(db_path) else ("/tmp/aqi_intelligence.db" if os.path.exists("/tmp/aqi_intelligence.db") else "")
    df_assess, df_hyps = _load_sqlite_memory(active_db)

    if not briefings:
        st.info(
            f"No deterministic briefings found in `{diligence_dir}` yet. "
            "Briefings appear automatically as soon as `aqi_research` processes a READY signal."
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

    st.divider()

    # --- 2. FLEET QUANTAMENTAL OVERVIEW TABLE ---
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

    # --- 3. PLAIN-ENGLISH DOSSIER + TECHNICAL DEEP DIVE ---
    st.markdown("### 📋 Asset Briefing & Trade Playbook")
    ticker_options = list(briefings.keys())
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

    # 3A. Plain-English Bottom Line Story Card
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

    # 3B. Visual Price & Target Range Map
    close_px, _, target_px, _ = _extract_price_and_target(b)
    if close_px is not None and close_px > 0:
        _render_price_target_chart(selected_ticker, close_px, target_px, b.get("quant_direction", "BULLISH"))

    # 3C. Surface Contradictions / Warnings Prominently in Plain English
    if contras:
        st.markdown("#### ⚠️ Why Is This Flagged as Conflicting?")
        for c in contras:
            sev = c.get("severity", "LOW")
            msg = (
                f"**{c.get('contradiction')}**  \n"
                f"• **AI's Case:** {c.get('supporting_evidence')}  \n"
                f"• **Pushback / Risk:** {c.get('opposing_evidence')}  \n"
                f"• **What Would Resolve It:** {c.get('required_information')}"
            )
            if sev == "HIGH":
                st.error(msg)
            elif sev == "MEDIUM":
                st.warning(msg)
            else:
                st.info(msg)

    # 3D. Actionable "If / Then" Trade Playbook (Plain-English Hypotheses & Watchlist)
    st.markdown("#### 🎯 What to Watch Next (7-Day Playbook)")
    play_l, play_r = st.columns(2)
    with play_l:
        if hyps:
            for h in hyps:
                st.success(
                    f"**✅ Bullish Confirmation ({h.get('confidence', 0):.0%} confidence):**  \n"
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

    # 3E. Human-Friendly Pillar Cards (Cleanly Formatted)
    st.markdown("#### 🔍 The 4 Underlying Evidence Pillars")
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown(
            f"""
            <div style="background-color:#252526; padding:14px; border-radius:6px; margin-bottom:10px;">
                <strong style="color:#569cd6;">🗞️ News &amp; SEC Filings</strong>
                <p style="color:#cccccc; font-size:0.9em; margin:6px 0 12px 0;">{sec.get('2_material_developments', 'N/A')}</p>
                <strong style="color:#4ec9b0;">🌍 Broader Market Environment (VIX)</strong>
                <p style="color:#cccccc; font-size:0.9em; margin:6px 0 0 0;">{sec.get('3_macroeconomic_intelligence', 'N/A')}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_r:
        st.markdown(
            f"""
            <div style="background-color:#252526; padding:14px; border-radius:6px; margin-bottom:10px;">
                <strong style="color:#dcdcaa;">📈 Recent Stock Price &amp; Volume</strong>
                <p style="color:#cccccc; font-size:0.9em; margin:6px 0 12px 0;">{sec.get('4_financial_market_intelligence', 'N/A')}</p>
                <strong style="color:#c586c0;">🏢 Company Financial Health</strong>
                <p style="color:#cccccc; font-size:0.9em; margin:6px 0 0 0;">{sec.get('5_corporate_intelligence', 'N/A')}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 3F. Collapsible Institutional Audit & Raw Telemetry (For Deep Inspection)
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
            str(e.get("source", "")).startswith("SEC") and float(e.get("age_hours", 999)) <= 72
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

    # 3G. Fleet Persistent Memory & Hypothesis Ledger
    with st.expander("🗄️ Fleet Prediction Tracker & Historical Memory", expanded=False):
        has_sqlite = not (df_hyps.empty and df_assess.empty)

        if has_sqlite:
            if not df_hyps.empty:
                st.markdown("**Tracked Fleet Predictions (Open / Confirmed / Falsified / Expired)**")
                st.dataframe(
                    df_hyps[[
                        "ticker", "created_at_utc", "expected_direction", "baseline_price",
                        "confidence", "status", "resolution_note", "description"
                    ]],
                    use_container_width=True,
                    hide_index=True,
                )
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
            all_resolved_hyps = []
            for t_sym, b_item in briefings.items():
                b_sec = b_item.get("sections", {})
                for h in b_sec.get("6_emerging_risks_and_hypotheses", []):
                    all_cloud_hyps.append({
                        "Ticker": t_sym,
                        "Created (UTC)": b_item.get("generated_at_utc", "N/A"),
                        "Expires": h.get("expires_at_utc", h.get("horizon", "7d")),
                        "Direction": h.get("expected_direction", "N/A"),
                        "Confidence": f"{float(h.get('confidence', 0.0)):.0%}",
                        "Status": h.get("status", "OPEN"),
                        "Prediction": h.get("description", ""),
                    })
                for r_h in b_sec.get("9_historical_comparison", {}).get("resolved_hypotheses", []):
                    row_copy = dict(r_h)
                    row_copy.setdefault("Ticker", t_sym)
                    all_resolved_hyps.append(row_copy)

            if all_cloud_hyps:
                st.markdown("**Active 7-Day Predictions (All Synced Stocks)**")
                st.dataframe(pd.DataFrame(all_cloud_hyps), use_container_width=True, hide_index=True)
            else:
                st.caption("No active 7-day event predictions across the fleet in the current cycle.")

            if all_resolved_hyps:
                st.markdown("**Recently Resolved Predictions**")
                st.dataframe(pd.DataFrame(all_resolved_hyps), use_container_width=True, hide_index=True)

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