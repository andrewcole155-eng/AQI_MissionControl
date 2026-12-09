"""
AQI Mission Control — Deterministic Research Intelligence UI Panel
Reads 12-section JSON/CSV briefings from observations/diligence_reports/
and temporal memory / hypothesis lifecycles (read-only) from aqi_intelligence.db,
with automatic Google Sheets fallback for Streamlit Cloud.
"""

import os
import json
import sqlite3
from typing import Dict, Any, List, Optional
import pandas as pd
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


def _alignment_badge_html(alignment: str) -> str:
    align = str(alignment).upper()
    if align == "ALIGNED":
        bg, fg = "#00ff41", "#111111"
    elif align == "CONFLICTING":
        bg, fg = "#ff4b4b", "#ffffff"
    elif align == "INSUFFICIENT_EVIDENCE":
        bg, fg = "#6c757d", "#ffffff"
    else:
        bg, fg = "#ffb000", "#111111"
    return (
        f"<span style='background-color:{bg}; color:{fg}; padding:3px 10px; "
        f"border-radius:4px; font-weight:bold; font-size:0.85em;'>{align}</span>"
    )


def render_research_intelligence_panel(
    diligence_dir: str,
    db_path: str,
    monitored_tickers: Optional[List[str]] = None,
) -> None:
    """Renders the full Research Intelligence tab in AQI Mission Control."""
    st.subheader("📰 Deterministic Research Intelligence & Quantamental Briefings")
    st.caption(
        "100% local, zero-LLM intelligence engine — SEC EDGAR filings, Alpaca/Google News RSS, "
        "Yahoo fundamentals, FRED macro, and SQLite temporal memory."
    )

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
    k1.metric("Briefings Active", f"{n_researched} / {total_tracked}")
    k2.metric("🟢 Aligned", f"{n_aligned}")
    k3.metric(
        "🔴 Conflicting",
        f"{n_conflicting}",
        delta="Review Contradictions" if n_conflicting > 0 else "Clear",
        delta_color="inverse" if n_conflicting > 0 else "normal",
    )
    k4.metric("Avg Confidence", f"{avg_conf:.3f}")
    k5.metric("Open Hypotheses", f"{open_hyps}")

    st.divider()

    # --- 2. FLEET QUANTAMENTAL OVERVIEW TABLE ---
    st.markdown("### 🧭 Fleet Quantamental Matrix")
    matrix_rows = []
    for ticker, b in briefings.items():
        sec = b.get("sections", {})
        conf_blk = sec.get("10_research_confidence", {})
        qc_blk = sec.get("12_evidence_register", {}).get("quality_control", {})
        macro_blk = sec.get("12_evidence_register", {}).get("macro", {})
        contras = sec.get("7_contradictory_evidence", [])

        matrix_rows.append({
            "Ticker": ticker,
            "Signal": b.get("quant_direction", "N/A"),
            "Alignment": b.get("quantamental_alignment", "N/A"),
            "Confidence": float(conf_blk.get("overall_research_confidence", 0.0)),
            "Quality": qc_blk.get("quality_grade", "N/A"),
            "Contradictions": len(contras),
            "Macro Regime": macro_blk.get("regime", "UNKNOWN"),
            "Primary Catalyst": b.get("primary_catalyst", ""),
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

    styled_matrix = df_matrix.style.map(_style_alignment, subset=["Alignment"]).format({"Confidence": "{:.3f}"})
    st.dataframe(styled_matrix, use_container_width=True, hide_index=True)

    st.divider()

    # --- 3. 12-SECTION INTERACTIVE TICKER DOSSIER ---
    st.markdown("### 📋 12-Section Intelligence Dossier")
    ticker_options = list(briefings.keys())
    selected_ticker = st.selectbox("Select Asset Briefing", ticker_options, index=0)

    b = briefings[selected_ticker]
    sec = b.get("sections", {})
    conf_blk = sec.get("10_research_confidence", {})
    ev_reg = sec.get("12_evidence_register", {})
    qc_blk = ev_reg.get("quality_control", {})
    contras = sec.get("7_contradictory_evidence", [])
    hyps = sec.get("6_emerging_risks_and_hypotheses", [])
    rels = sec.get("8_event_and_relationship_intelligence", [])
    delta_blk = sec.get("9_historical_comparison", {})
    priorities = sec.get("11_monitoring_priorities", [])

    # Dossier Header Card
    badge = _alignment_badge_html(b.get("quantamental_alignment", "N/A"))
    st.markdown(
        f"""
        <div style="background-color:#1e1e1e; border-left:5px solid #569cd6; padding:16px; border-radius:6px; margin-bottom:14px;">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <div>
                    <strong style="font-size:1.35em; color:#ffffff;">{selected_ticker}</strong>
                    &nbsp;&nbsp;{badge}
                    <span style="color:#cccccc; margin-left:10px; font-size:0.9em;">Signal: <strong>{b.get('quant_direction')}</strong></span>
                </div>
                <div style="color:#9e9e9e; font-size:0.85em;">
                    Generated: {b.get('generated_at_utc')} &bull; Quality: <strong>{qc_blk.get('quality_grade', 'N/A')}</strong>
                </div>
            </div>
            <p style="margin:10px 0 0 0; color:#dcdcdc; font-size:0.95em; line-height:1.5;">
                <strong>1. Executive Assessment:</strong> {sec.get('1_executive_assessment', 'N/A')}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 5-Axis Research Confidence Bar (Section 10)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Source Quality", f"{conf_blk.get('source_quality', 0.0):.3f}")
    c2.metric("Evidence Strength", f"{conf_blk.get('evidence_strength', 0.0):.3f}")
    c3.metric("Classification", f"{conf_blk.get('classification_confidence', 0.0):.3f}")
    c4.metric("Relationships", f"{conf_blk.get('relationship_confidence', 0.0):.3f}")
    c5.metric(
        "Overall Confidence",
        f"{conf_blk.get('overall_research_confidence', 0.0):.3f}",
        conf_blk.get("sufficiency_label", ""),
    )

    # Surface Contradictions Prominently (Section 7)
    if contras:
        st.markdown("#### ⚠️ 7. Contradictory Evidence Detected")
        for c in contras:
            sev = c.get("severity", "LOW")
            msg = (
                f"**[{sev}] {c.get('contradiction')}**  \n"
                f"• *Supporting:* {c.get('supporting_evidence')}  \n"
                f"• *Opposing:* {c.get('opposing_evidence')}  \n"
                f"• *Verification Needed:* {c.get('required_information')}"
            )
            if sev == "HIGH":
                st.error(msg)
            elif sev == "MEDIUM":
                st.warning(msg)
            else:
                st.info(msg)

    # Core Intelligence Pillars (Sections 2, 3, 4, 5)
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown(
            f"""
            <div style="background-color:#252526; padding:14px; border-radius:6px; margin-bottom:10px;">
                <strong style="color:#569cd6;">2. Material Developments</strong>
                <p style="color:#cccccc; font-size:0.9em; margin:6px 0 12px 0;">{sec.get('2_material_developments', 'N/A')}</p>
                <strong style="color:#4ec9b0;">3. Macroeconomic Intelligence</strong>
                <p style="color:#cccccc; font-size:0.9em; margin:6px 0 0 0;">{sec.get('3_macroeconomic_intelligence', 'N/A')}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_r:
        st.markdown(
            f"""
            <div style="background-color:#252526; padding:14px; border-radius:6px; margin-bottom:10px;">
                <strong style="color:#dcdcaa;">4. Financial Market Intelligence</strong>
                <p style="color:#cccccc; font-size:0.9em; margin:6px 0 12px 0;">{sec.get('4_financial_market_intelligence', 'N/A')}</p>
                <strong style="color:#c586c0;">5. Corporate Intelligence</strong>
                <p style="color:#cccccc; font-size:0.9em; margin:6px 0 0 0;">{sec.get('5_corporate_intelligence', 'N/A')}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Sections 6, 8, 9, 11 in Structured Columns
    col_b1, col_b2 = st.columns(2)
    with col_b1:
        st.markdown("#### 🔬 6. Emerging Risks & Hypotheses")
        if hyps:
            for h in hyps:
                st.markdown(
                    f"- **[{h.get('expected_direction')} | Conf {h.get('confidence', 0):.2f}]** {h.get('description')}  \n"
                    f"  *Confirm:* {h.get('confirmation_requirements')} | *Falsify:* {h.get('falsification_conditions')}"
                )
        else:
            st.caption("No active hypotheses triggered above threshold.")

        st.markdown("#### 🔗 8. Event & Relationship Intelligence")
        if rels:
            for r in rels:
                st.markdown(
                    f"- **{r.get('trigger_event')}** → {r.get('related_event')} "
                    f"`[{r.get('relationship_type')}, conf={r.get('confidence', 0):.2f}, {r.get('horizon')}]`"
                )
        else:
            st.caption("No high-priority structural relationships triggered.")

    with col_b2:
        st.markdown("#### 🕒 9. Historical Comparison (Temporal Delta)")
        st.info(delta_blk.get("summary", "No prior historical snapshot recorded."))

        st.markdown("#### 🎯 11. Monitoring Priorities")
        for p in priorities:
            st.markdown(f"- {p}")

    # Section 12: Evidence Register & Quality Limitations
    with st.expander("🗂️ 12. Evidence Register, Extracted Events & Limitations", expanded=False):
        events = ev_reg.get("events", [])
        if events:
            df_ev = pd.DataFrame([
                {
                    "Source": e.get("source"),
                    "Date": e.get("publication_date"),
                    "Epistemic": e.get("epistemic_status"),
                    "Direction": e.get("directional_impact"),
                    "Conf": round(float(e.get("extraction_confidence", 0.0)), 2),
                    "Headline": e.get("headline"),
                }
                for e in events
            ])
            st.dataframe(df_ev, use_container_width=True, hide_index=True)
        else:
            st.caption("No discrete filings or news events extracted in this cycle.")

        lims = qc_blk.get("limitations", []) + qc_blk.get("warnings", [])
        if lims:
            st.markdown("**Quality Control Disclosures:**")
            for lim in lims:
                st.caption(f"• {lim}")

    # Fleet Persistent Memory & Hypothesis Lifecycle Tracker (SQLite Primary + Cloud JSON Fallback)
    with st.expander("🗄️ Fleet Persistent Memory & Hypothesis Ledger", expanded=False):
        has_sqlite = not (df_hyps.empty and df_assess.empty)

        if has_sqlite:
            if not df_hyps.empty:
                st.markdown("**Tracked Fleet Hypotheses (Open / Confirmed / Falsified / Expired)**")
                st.dataframe(
                    df_hyps[[
                        "ticker", "created_at_utc", "expected_direction", "baseline_price",
                        "confidence", "status", "resolution_note", "description"
                    ]],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.caption("No SQLite hypotheses recorded across the fleet yet.")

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
            st.caption("☁️ Cloud Mode: Displaying active hypotheses across all synced briefings (local SQLite DB resides on VPS).")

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
                        "Confidence": round(float(h.get("confidence", 0.0)), 2),
                        "Status": h.get("status", "OPEN"),
                        "Description": h.get("description", ""),
                    })
                for r_h in b_sec.get("9_historical_comparison", {}).get("resolved_hypotheses", []):
                    row_copy = dict(r_h)
                    row_copy.setdefault("Ticker", t_sym)
                    all_resolved_hyps.append(row_copy)

            if all_cloud_hyps:
                st.markdown("**Active Fleet Hypotheses (All Synced Tickers)**")
                st.dataframe(pd.DataFrame(all_cloud_hyps), use_container_width=True, hide_index=True)
            else:
                st.caption("No active hypotheses across the fleet in the current briefing cycle.")

            if all_resolved_hyps:
                st.markdown("**Recently Resolved Fleet Hypotheses**")
                st.dataframe(pd.DataFrame(all_resolved_hyps), use_container_width=True, hide_index=True)

            st.markdown(f"**Latest Synced Assessment Snapshot ({selected_ticker})**")
            macro_blk = ev_reg.get("macro", {})
            price_blk = ev_reg.get("price_action", {})
            latest_snap = [{
                "Ticker": selected_ticker,
                "Assessed (UTC)": b.get("generated_at_utc", "N/A"),
                "Direction": b.get("quant_direction", "N/A"),
                "Alignment": b.get("quantamental_alignment", "N/A"),
                "Confidence": round(float(conf_blk.get("overall_research_confidence", 0.0)), 3),
                "Contradictions": len(contras),
                "Macro Regime": macro_blk.get("regime", "UNKNOWN"),
                "Latest Close": price_blk.get("latest_close", "N/A"),
            }]
            st.dataframe(pd.DataFrame(latest_snap), use_container_width=True, hide_index=True)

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