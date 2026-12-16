"""
AQI Mission Control — Deterministic Research Intelligence UI Panel (v11.1.0-FROZEN)
Reads 12-section JSON briefings from observations/diligence_reports/,
live V11.1 model gate & conviction floors from model_inference_state.json,
weekly governance audit from research_edge_audit.json, and temporal memory /
hypothesis lifecycles (read-only) from aqi_intelligence.db,
with automatic Google Sheets fallback for Streamlit Cloud.
"""

import html
import json
import math
import os
import re
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

import gspread
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

HARD_VETO_TOKENS = (
    "SUSPENDED_BASE_EDGE",
    "SUSPENDED_DRIFT",
    "SUSPENDED_EARNINGS",
    "QUARANTINED",
    "QUARANTINED_CASH",
    "ABORTED",
    "HALTED",
    "SHADOW",
    "FAILED_VALIDATION",
    "OFFLINE",
)


def _resolve_gspread_client() -> Optional[gspread.Client]:
    """Resolves Google Sheets service account from st.secrets (Cloud) or config JSON (Docker/VPS)."""
    try:
        if "gcp_service_account" in st.secrets:
            return gspread.service_account_from_dict(dict(st.secrets["gcp_service_account"]))
    except Exception:
        pass

    root_dir = "/app" if os.path.exists("/app") else "/home/andrew/.ssh/Trading/Alpaca_V2"
    candidate_paths = [
        os.path.join(root_dir, "config", "google_creds.json"),
        "/app/config/google_creds.json",
        os.path.join(root_dir, "config", "config.json"),
        os.path.join(root_dir, "config", "config_Alpaca_REAL_V2.json"),
    ]
    for path in dict.fromkeys(candidate_paths):
        if not os.path.exists(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                continue
            if "client_email" in data and "private_key" in data:
                return gspread.service_account_from_dict(data)
            for key in ("gcp_service_account", "service_account", "google_sheets"):
                nested = data.get(key)
                if isinstance(nested, dict) and "client_email" in nested and "private_key" in nested:
                    return gspread.service_account_from_dict(nested)
        except Exception:
            continue
    return None


def _md_bold_to_html(text: str) -> str:
    """Safely escapes raw text and converts **bold** markers into HTML <strong> tags."""
    escaped = html.escape(str(text or ""))
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)


@st.cache_data(ttl=60)
def _load_briefings(
    diligence_dir: str,
    monitored_tickers: Optional[Tuple[str, ...]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Loads *_briefing.json from local disk first, supplementing from Google Sheets when needed."""
    briefings: Dict[str, Dict[str, Any]] = {}
    allowed = {t.strip().upper() for t in monitored_tickers if t.strip()} if monitored_tickers else None

    # 1. Primary: Local VPS Disk (when running inside Docker aqi_dashboard)
    if diligence_dir and os.path.isdir(diligence_dir):
        for fname in os.listdir(diligence_dir):
            if not fname.endswith("_briefing.json"):
                continue
            fpath = os.path.join(diligence_dir, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                ticker = str(data.get("ticker") or fname.replace("_briefing.json", "")).strip().upper()
                if ticker and (allowed is None or ticker in allowed):
                    briefings[ticker] = data
            except Exception:
                continue

    # 2. Secondary: Google Sheets Bridge (Streamlit Cloud or missing local tickers)
    need_sheets = (not briefings) or (allowed is not None and len(briefings) < len(allowed))
    if need_sheets:
        try:
            gc = _resolve_gspread_client()
            if gc is not None:
                sh = gc.open("Angel_Bot_Logs")
                ws = sh.worksheet("Research_Briefings")
                rows = ws.get_all_records()
                for r in rows:
                    raw_json = r.get("Briefing_JSON")
                    if not raw_json:
                        continue
                    data = json.loads(raw_json)
                    ticker = str(data.get("ticker") or r.get("Ticker", "")).strip().upper()
                    if not ticker or (allowed is not None and ticker not in allowed):
                        continue
                    existing_ts = str(briefings.get(ticker, {}).get("generated_at_utc", ""))
                    incoming_ts = str(data.get("generated_at_utc", ""))
                    if ticker not in briefings or incoming_ts > existing_ts:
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
def _load_quant_gate_state(diligence_dir: str) -> Dict[str, Dict[str, Any]]:
    """Loads V11.1 per-ticker readiness, probation floor, and OOS/Live IR from disk or Sheets."""
    obs_dir = os.path.dirname(os.path.abspath(diligence_dir)) if diligence_dir else ""
    candidates = [
        os.path.join(obs_dir, "model_inference_state.json"),
        "/app/observations/model_inference_state.json",
    ]
    payload: Optional[Dict[str, Any]] = None

    for path in dict.fromkeys(candidates):
        if path and os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                break
            except Exception:
                continue

    if payload is None:
        try:
            gc = _resolve_gspread_client()
            if gc is not None:
                sh = gc.open("Angel_Bot_Logs")
                ws = sh.worksheet("Inference_State")
                chunks = [row[0] for row in ws.col_values(1) if row] if False else ws.col_values(1)
                if chunks:
                    payload = json.loads("".join(chunks))
        except Exception:
            payload = None

    if not isinstance(payload, dict):
        return {}

    raw_sig = payload.get("signals") if isinstance(payload.get("signals"), dict) else {}
    raw_tkr = payload.get("tickers") if isinstance(payload.get("tickers"), dict) else {}
    merged: Dict[str, Dict[str, Any]] = {}
    for src in (raw_sig, raw_tkr):
        for k, v in src.items():
            if isinstance(v, dict):
                merged.setdefault(str(k).upper(), {}).update(v)
    return merged


@st.cache_data(ttl=60)
def _load_edge_audit(diligence_dir: str) -> Optional[Dict[str, Any]]:
    """Loads the weekly Stage 1 -> Stage 2 audit report from diligence_reports/ or observations/."""
    obs_dir = os.path.dirname(os.path.abspath(diligence_dir)) if diligence_dir else ""
    candidate_paths = [
        os.path.join(diligence_dir, "research_edge_audit.json") if diligence_dir else "",
        os.path.join(obs_dir, "research_edge_audit.json") if obs_dir else "",
        "/app/observations/diligence_reports/research_edge_audit.json",
        "/app/observations/research_edge_audit.json",
    ]
    for audit_path in dict.fromkeys(candidate_paths):
        if audit_path and os.path.exists(audit_path):
            try:
                with open(audit_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                continue
    return None


@st.cache_data(ttl=30)
def _load_sqlite_memory(db_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Reads assessment history and hypothesis ledger in read-only mode."""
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


def _resolve_ticker_gate_summary(
    ticker: str,
    b: Dict[str, Any],
    quant_state_map: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Resolves V11.1 gate badge, conviction floor, and base/live IR for a ticker."""
    st_entry = quant_state_map.get(ticker.upper(), {})
    canon = st_entry.get("canonical_signal") if isinstance(st_entry.get("canonical_signal"), dict) else {}
    meta = canon.get("metadata") if isinstance(canon.get("metadata"), dict) else {}

    readiness = str(
        st_entry.get("readiness_status")
        or canon.get("readiness_status")
        or meta.get("readiness_status")
        or ""
    ).strip().upper()
    health = str(
        st_entry.get("model_health")
        or meta.get("model_health")
        or ""
    ).strip().upper()
    deployment = str(
        st_entry.get("deployment_status")
        or meta.get("deployment_status")
        or ""
    ).strip().upper()
    is_prob = bool(
        st_entry.get("probation_high_conviction")
        or meta.get("probation_high_conviction")
        or readiness.startswith("PROBATION")
        or health == "PROBATIONARY"
    )
    raw_floor = (
        st_entry.get("applied_confidence_threshold")
        or meta.get("applied_confidence_threshold")
    )

    q_ctx = str(b.get("quant_context", ""))
    if not readiness and q_ctx:
        if any(tok in q_ctx.upper() for tok in HARD_VETO_TOKENS):
            readiness = "QUARANTINED_CASH"
        elif "PROBATIONARY" in q_ctx.upper():
            is_prob = True
            readiness = "READY"
        else:
            readiness = "READY"

    if raw_floor is None and q_ctx:
        m_thr = re.search(r"threshold=([0-9]+(?:\.[0-9]+)?)", q_ctx)
        m_flr = re.search(r"([0-9]{2})%\s+conviction floor", q_ctx)
        if m_thr:
            raw_floor = float(m_thr.group(1))
        elif m_flr:
            raw_floor = float(m_flr.group(1)) / 100.0

    floor = float(raw_floor) if raw_floor is not None else (0.48 if is_prob else 0.43)
    is_vetoed = (
        any(tok in readiness for tok in HARD_VETO_TOKENS)
        or any(tok in deployment for tok in ("QUARANTINE", "SHADOW", "HALTED", "ABORTED"))
        or health in ("QUARANTINED", "ABORTED")
    )

    if is_vetoed:
        gate_label = "QUARANTINED (Cash)"
    elif is_prob:
        gate_label = f"PROBATION ({floor:.0%})"
    elif health == "DEGRADED":
        gate_label = f"DEGRADED ({floor:.0%})"
    elif readiness:
        gate_label = f"READY ({floor:.0%})"
    else:
        gate_label = "—"

    return {
        "gate_label": gate_label,
        "floor": floor,
        "is_vetoed": is_vetoed,
        "is_probation": is_prob,
        "base_ir": st_entry.get("base_ir"),
        "live_ir": st_entry.get("live_ir"),
        "live_trades": int(st_entry.get("live_trades", 0) or 0),
        "signal_str": st_entry.get("signal"),
    }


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


def _extract_price_and_target(
    b: Dict[str, Any],
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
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
        f"border-radius:4px; font-weight:bold; font-size:0.85em;'>{html.escape(label)}</span>"
    )


def _build_plain_english_thesis(
    ticker: str,
    b: Dict[str, Any],
    gate_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """Translates quantitative + fundamental + universe fields into HTML-safe narrative strings."""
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
    g_info = gate_info or {}

    close_px, ret_1d, target_px, rev_growth = _extract_price_and_target(b)
    vix_regime = str(macro_blk.get("regime", "NORMAL")).title()

    if g_info.get("is_vetoed"):
        action_phrase = "QUARANTINED IN CASH (Entry Veto Active)"
    elif direction == "BULLISH":
        action_phrase = "BUY (Go Long)"
    elif direction == "BEARISH":
        action_phrase = "SELL / SHORT"
    else:
        action_phrase = "HOLD / MONITOR"

    parts = []
    if close_px is not None:
        z_str = f", {pm_blk['return_1d_zscore']:+.2f}σ" if pm_blk.get("return_1d_zscore") is not None else ""
        move_str = f" (after a {ret_1d:+.1f}%{z_str} daily move)" if ret_1d is not None else ""
        parts.append(f"Current posture for **{ticker}** is **{action_phrase}** at **${close_px:.2f}**{move_str}.")
    else:
        parts.append(f"Current posture for **{ticker}** is **{action_phrase}**.")

    if g_info.get("is_probation"):
        parts.append(f"Model is operating under a calibrated **{g_info.get('floor', 0.48):.0%}** probationary floor.")

    if alignment == "ALIGNED":
        parts.append("Real-world company data and market trends **agree** with this trade.")
    elif alignment == "CONFLICTING":
        parts.append(
            f"However, real-world evidence shows **{len(contras)} conflict(s)** against this direction—treat with caution."
        )
    else:
        parts.append("Real-world catalysts are currently quiet or mixed.")

    highlights = []
    if g_info.get("gate_label") and g_info["gate_label"] != "—":
        highlights.append(f"**V11.1 Gate:** {g_info['gate_label']}")
    if g_info.get("base_ir") is not None:
        highlights.append(f"**OOS IR:** {float(g_info['base_ir']):+.2f}")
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

    if g_info.get("is_vetoed"):
        verdict_color = "#9ca3af"
        verdict_title = "🛡️ Bottom Line: Model Quarantined in Cash — Awaiting Walk-Forward Edge Recovery"
    elif alignment == "ALIGNED":
        verdict_color = "#00ff41"
        verdict_title = "🟢 Bottom Line: Fundamental Tailwinds Confirm AI Signal"
    elif alignment == "CONFLICTING":
        verdict_color = "#ff4b4b"
        verdict_title = "🔴 Bottom Line: Fundamental Red Flags — Verify Before Sizing Up"
    else:
        verdict_color = "#ffb000"
        verdict_title = "🟡 Bottom Line: Technical / Quant-Driven Setup (Quiet News Cycle)"

    html_story = _md_bold_to_html(" ".join(parts))
    html_bullets = " &nbsp;&bull;&nbsp; ".join(_md_bold_to_html(h) for h in highlights)

    return {
        "color": verdict_color,
        "title": html.escape(verdict_title),
        "story": html_story,
        "bullets": html_bullets,
    }


def _render_price_target_chart(
    ticker: str,
    close_px: float,
    target_px: Optional[float],
    direction: str,
    hurdle_pct: float = 5.0,
) -> None:
    """Renders a direction-accurate horizontal price & volatility-scaled hurdle map."""
    dir_u = str(direction).upper()
    h_frac = hurdle_pct / 100.0

    if dir_u == "BEARISH":
        confirm_px = close_px * (1.0 - h_frac)
        invalid_px = close_px * (1.0 + h_frac)
        points_x = [confirm_px, close_px, invalid_px]
        points_labels = [
            f"Short Confirm<br>${confirm_px:.2f} (-{hurdle_pct:.1f}%)",
            f"Current Price<br>${close_px:.2f}",
            f"Short Stop / Invalid<br>${invalid_px:.2f} (+{hurdle_pct:.1f}%)",
        ]
        points_colors = ["#00ff41", "#ffffff", "#ff4b4b"]
    elif dir_u == "BULLISH":
        confirm_px = close_px * (1.0 + h_frac)
        invalid_px = close_px * (1.0 - h_frac)
        points_x = [invalid_px, close_px, confirm_px]
        points_labels = [
            f"Long Stop / Invalid<br>${invalid_px:.2f} (-{hurdle_pct:.1f}%)",
            f"Current Price<br>${close_px:.2f}",
            f"Long Confirm<br>${confirm_px:.2f} (+{hurdle_pct:.1f}%)",
        ]
        points_colors = ["#ff4b4b", "#ffffff", "#00ff41"]
    else:
        low_band = close_px * (1.0 - h_frac)
        high_band = close_px * (1.0 + h_frac)
        points_x = [low_band, close_px, high_band]
        points_labels = [
            f"Lower Vol Band<br>${low_band:.2f} (-{hurdle_pct:.1f}%)",
            f"Current Price<br>${close_px:.2f}",
            f"Upper Vol Band<br>${high_band:.2f} (+{hurdle_pct:.1f}%)",
        ]
        points_colors = ["#ffb000", "#ffffff", "#ffb000"]

    if target_px and target_px > 0:
        upside = ((target_px - close_px) / close_px) * 100.0
        points_x.append(target_px)
        points_labels.append(f"Wall St. Target<br>${target_px:.2f} ({upside:+.1f}%)")
        points_colors.append("#569cd6")

    low_bound = min(points_x) * 0.96
    high_bound = max(points_x) * 1.04

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[low_bound, high_bound],
            y=[1, 1],
            mode="lines",
            line=dict(color="#444444", width=6),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=points_x,
            y=[1] * len(points_x),
            mode="markers+text",
            text=points_labels,
            textposition=["bottom center", "top center", "bottom center", "top center"][: len(points_x)],
            textfont=dict(color="#e0e0e0", size=11),
            marker=dict(size=14, color=points_colors, line=dict(color="#111111", width=2)),
            hovertemplate="%{text}<extra></extra>",
            showlegend=False,
        )
    )
    fig.update_layout(
        title=dict(
            text=f"📍 {ticker} Price Map ({dir_u}): Vol-Scaled Hurdle (±{hurdle_pct:.1f}%) vs. Analyst Target",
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


def _synthesize_markdown_fallback(ticker: str, b: Dict[str, Any]) -> str:
    """Synthesizes a clean Markdown briefing for Streamlit Cloud downloads when local .md is absent."""
    sec = b.get("sections", {})
    lines = [
        f"# AQI Deterministic Research Briefing — {ticker}",
        f"- **Generated (UTC):** {b.get('generated_at_utc', 'N/A')}",
        f"- **Quant Direction:** {b.get('quant_direction', 'N/A')}",
        f"- **Quantamental Alignment:** {b.get('quantamental_alignment', 'N/A')}",
        f"- **Primary Catalyst:** {b.get('primary_catalyst', 'N/A')}",
        "",
        "## Material Developments",
        str(sec.get("2_material_developments", "N/A")),
        "",
        "## Macroeconomic Intelligence",
        str(sec.get("3_macroeconomic_intelligence", "N/A")),
        "",
        "## Financial Market Intelligence",
        str(sec.get("4_financial_market_intelligence", "N/A")),
        "",
        "## Corporate Intelligence",
        str(sec.get("5_corporate_intelligence", "N/A")),
    ]
    return "\n".join(lines)


def _render_universe_intelligence_panel(briefings: Dict[str, Dict[str, Any]]) -> None:
    """Renders the 12-Ticker Cross-Sectional Universe Intelligence table and 20D RS vs SPY bar chart."""
    st.markdown("### 🌐 Universe Intelligence (12-Ticker Cross-Sectional Rank & Risk)")
    st.caption(
        "Ranks monitored tickers by 20-day return, compares relative strength vs. SPY, "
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

        rows.append(
            {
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
            }
        )

    if not rows:
        return

    df_univ = pd.DataFrame(rows).sort_values("_rank_sort", ascending=True).drop(columns=["_rank_sort"])

    df_chart = df_univ.dropna(subset=["20D RS vs SPY %"]).sort_values("20D RS vs SPY %", ascending=True)
    if not df_chart.empty:
        colors = ["#00ff41" if v >= 0 else "#ff4b4b" for v in df_chart["20D RS vs SPY %"]]
        fig_rs = go.Figure(
            go.Bar(
                x=df_chart["20D RS vs SPY %"],
                y=df_chart["Ticker"],
                orientation="h",
                marker_color=colors,
                text=[f"{v:+.1f}%" for v in df_chart["20D RS vs SPY %"]],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>20D RS vs SPY: %{x:+.2f}%<extra></extra>",
            )
        )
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
        "Cross-checks V11.1 Quantum-PPO signals against SEC EDGAR filings, financial news, Wall Street targets, "
        "FRED macro spreads (VIX, 10Y-2Y, HY OAS), and 12-ticker cross-sectional universe correlation."
    )

    with st.expander("📖 How to Read Every Panel & Verify Accuracy (Plain-English Guide)", expanded=False):
        st.markdown(
            """
#### 1. What Each Metric Means
- **Quant Gate (`READY`, `PROBATION`, `QUARANTINED`):** Shows each model's live V11.1 Walk-Forward gate and active conviction threshold (`43%` standard READY, `42%–50%` Probationary, or Cash-Hold Quarantine).
- **AI Signal (`BULLISH` / `BEARISH` / `NEUTRAL`):** What your Quantum-PPO / STGNN model wants to trade (`GO_LONG` vs. `GO_SHORT`) based on its active feature manifold.
- **Real-World Fit (`ALIGNED` vs. `CONFLICTING`):**
  - **🟢 Aligned:** Company filings, revenue/margins, analyst targets, and macro regime support the AI's trade direction.
  - **🔴 Conflicting:** Real-world fundamentals, macro spreads, or headlines push against the AI's direction.
- **20D RS vs. SPY & Universe Rank:** Measures excess return over the S&P 500 and ranks all 12 tickers (`#1` strongest to `#12` weakest) to isolate idiosyncratic strength from broad market beta.
- **Vol-Scaled Hurdle (`±3% – ±15%`):** Hypothesis confirmation/falsification bands scale automatically to each stock's 20-day realized volatility instead of using a flat `±5%` threshold.

#### 2. Governance & Audit Discipline
- **Deterministic Pipeline:** Figures come directly from SEC EDGAR, FRED, Yahoo Finance, and Alpaca without LLM hallucination.
- **Weekly Governance Gate (`audit_research_edge.py`):** Every Sunday at 5:00 PM AEST, resolved hypotheses are audited for confirmation rate (`>=55%`) and Brier calibration (`<=0.23`) across 30+ resolved hypotheses before graduating from Stage 1 Advisory to Stage 2 sizing.
            """
        )

    ticker_tuple = tuple(monitored_tickers) if monitored_tickers else None
    briefings = _load_briefings(diligence_dir, monitored_tickers=ticker_tuple)
    quant_state_map = _load_quant_gate_state(diligence_dir)
    edge_audit = _load_edge_audit(diligence_dir)
    active_db = (
        db_path
        if (db_path and os.path.exists(db_path))
        else ("/tmp/aqi_intelligence.db" if os.path.exists("/tmp/aqi_intelligence.db") else "")
    )
    df_assess, df_hyps = _load_sqlite_memory(active_db)

    if not briefings:
        st.info(
            f"No deterministic briefings found in `{diligence_dir}` yet. "
            "Briefings appear automatically once `aqi_research` processes signals or runs `--once`."
        )
        return

    if monitored_tickers:
        allowed_set = {t.upper() for t in monitored_tickers}
        if not df_hyps.empty and "ticker" in df_hyps.columns:
            df_hyps = df_hyps[df_hyps["ticker"].str.upper().isin(allowed_set)]
        if not df_assess.empty and "ticker" in df_assess.columns:
            df_assess = df_assess[df_assess["ticker"].str.upper().isin(allowed_set)]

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
        f"{vix_chg:+.2f} d/d ({macro_snap.get('regime', 'N/A')})"
        if vix_chg is not None
        else macro_snap.get("regime", ""),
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
    gate_cache: Dict[str, Dict[str, Any]] = {}
    for ticker, b in briefings.items():
        sec = b.get("sections", {})
        conf_blk = sec.get("10_research_confidence", {})
        ev_reg = sec.get("12_evidence_register", {}) or {}
        macro_blk = ev_reg.get("macro", {}) or {}
        contras = sec.get("7_contradictory_evidence", [])

        ok_sources, tot_sources = _extract_feed_counts(b)
        g_info = _resolve_ticker_gate_summary(ticker, b, quant_state_map)
        gate_cache[ticker] = g_info

        matrix_rows.append(
            {
                "Ticker": ticker,
                "Quant Gate": g_info["gate_label"],
                "AI Signal": "HOLD (Quarantined)" if g_info["is_vetoed"] else b.get("quant_direction", "N/A"),
                "Real-World Fit": b.get("quantamental_alignment", "N/A"),
                "Evidence Score": f"{float(conf_blk.get('overall_research_confidence', 0.0)):.0%}",
                "Feeds Live": f"{ok_sources}/{tot_sources}",
                "Red Flags": len(contras),
                "Market Mood": macro_blk.get("regime", "NORMAL"),
                "Main Story / Catalyst": b.get("primary_catalyst", ""),
                "Updated (UTC)": b.get("generated_at_utc", ""),
            }
        )

    df_matrix = pd.DataFrame(matrix_rows)

    def _style_alignment(val):
        s = str(val).upper()
        if s == "ALIGNED":
            return "color: #00ff41; font-weight: bold;"
        if s == "CONFLICTING":
            return "color: #ff4b4b; font-weight: bold;"
        return "color: #ffb000; font-weight: bold;"

    def _style_gate(val):
        s = str(val).upper()
        if s.startswith("READY"):
            return "color: #00ff41; font-weight: bold;"
        if s.startswith("PROBATION"):
            return "color: #ffb000; font-weight: bold;"
        if "QUARANTINED" in s or "DEGRADED" in s:
            return "color: #9ca3af; font-weight: bold;"
        return ""

    styled_matrix = (
        df_matrix.style
        .map(_style_alignment, subset=["Real-World Fit"])
        .map(_style_gate, subset=["Quant Gate"])
    )
    st.dataframe(styled_matrix, use_container_width=True, hide_index=True)

    st.divider()

    # --- 4. PLAIN-ENGLISH DOSSIER + TECHNICAL DEEP DIVE ---
    st.markdown("### 📋 Asset Briefing & Trade Playbook")
    ticker_options = sorted(briefings.keys())
    selected_ticker = st.selectbox("Choose a Stock to Inspect", ticker_options, index=0)

    b = briefings[selected_ticker]
    sel_gate = gate_cache.get(selected_ticker) or _resolve_ticker_gate_summary(selected_ticker, b, quant_state_map)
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
    thesis = _build_plain_english_thesis(selected_ticker, b, gate_info=sel_gate)
    badge = _alignment_badge_html(b.get("quantamental_alignment", "N/A"))
    ok_src, tot_src = _extract_feed_counts(b)
    intent_str = "HOLD (Quarantined)" if sel_gate.get("is_vetoed") else str(b.get("quant_direction", "NEUTRAL"))

    st.markdown(
        f"""
        <div style="background-color:#1e1e1e; border-left:6px solid {thesis['color']}; padding:18px; border-radius:8px; margin-bottom:14px;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <div>
                    <strong style="font-size:1.4em; color:#ffffff;">{html.escape(selected_ticker)}</strong>
                    &nbsp;&nbsp;{badge}
                    <span style="color:#cccccc; margin-left:10px; font-size:0.92em;">
                        AI Intent: <strong>{html.escape(intent_str)}</strong>
                        &bull; Gate: <strong>{html.escape(sel_gate.get('gate_label', '—'))}</strong>
                    </span>
                </div>
                <div style="color:#9e9e9e; font-size:0.85em;">
                    Data Coverage: <strong>{ok_src}/{tot_src} Feeds Live</strong> &bull; {html.escape(str(b.get('generated_at_utc', '')))}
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
        chart_dir = "NEUTRAL" if sel_gate.get("is_vetoed") else str(b.get("quant_direction", "NEUTRAL"))
        _render_price_target_chart(
            selected_ticker,
            close_px,
            target_px,
            chart_dir,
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
                "The AI is trading price/volume structure under standard ATR & MFE Ratchet stop rules."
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
                <p style="color:#cccccc; font-size:0.9em; margin:6px 0 12px 0;">{html.escape(str(sec.get('2_material_developments', 'N/A')))}</p>
                <strong style="color:#4ec9b0;">🌍 Broader Macro (VIX, Curve, Credit &amp; Cole Pulse)</strong>
                <p style="color:#cccccc; font-size:0.9em; margin:6px 0 0 0;">{html.escape(str(sec.get('3_macroeconomic_intelligence', 'N/A')))}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_r:
        st.markdown(
            f"""
            <div style="background-color:#252526; padding:14px; border-radius:6px; margin-bottom:10px;">
                <strong style="color:#dcdcaa;">📈 Price, Volatility, SPY RS &amp; Universe Peers</strong>
                <p style="color:#cccccc; font-size:0.9em; margin:6px 0 12px 0;">{html.escape(str(sec.get('4_financial_market_intelligence', 'N/A')))}</p>
                <strong style="color:#c586c0;">🏢 Company Health, Positioning &amp; Earnings</strong>
                <p style="color:#cccccc; font-size:0.9em; margin:6px 0 0 0;">{html.escape(str(sec.get('5_corporate_intelligence', 'N/A')))}</p>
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
            df_ev = pd.DataFrame(
                [
                    {
                        "Source": e.get("source"),
                        "Date": e.get("publication_date"),
                        "Type": e.get("epistemic_status"),
                        "Impact": e.get("directional_impact"),
                        "Conf": f"{float(e.get('extraction_confidence', 0.0)):.0%}",
                        "Headline": e.get("headline"),
                    }
                    for e in events
                ]
            )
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
                        "hurdle_pct", "confidence", "status", "resolution_note", "description",
                    ]
                    if c in df_hyps.columns
                ]
                st.dataframe(df_hyps[hyp_cols], use_container_width=True, hide_index=True)
            else:
                st.caption("No SQLite predictions recorded across the fleet yet.")

            if not df_assess.empty:
                t_hist = df_assess[df_assess["ticker"] == selected_ticker]
                if not t_hist.empty:
                    st.markdown(f"**Historical Assessment Snapshots ({selected_ticker})**")
                    st.dataframe(
                        t_hist[
                            [
                                "assessed_at_utc", "quant_direction", "quantamental_alignment",
                                "overall_confidence", "contradiction_count", "macro_regime", "latest_close",
                            ]
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )
        else:
            st.caption("☁️ Cloud Mode: Showing active predictions across synced briefings (full SQLite history resides on VPS).")

            all_cloud_hyps = []
            for t_sym, b_item in briefings.items():
                b_sec = b_item.get("sections", {})
                for h in b_sec.get("6_emerging_risks_and_hypotheses", []):
                    all_cloud_hyps.append(
                        {
                            "Ticker": t_sym,
                            "Created (UTC)": b_item.get("generated_at_utc", "N/A"),
                            "Expires": h.get("expires_at_utc", h.get("horizon", "7d")),
                            "Direction": h.get("expected_direction", "N/A"),
                            "Hurdle": f"±{h.get('hurdle_pct', 5.0):.1f}%",
                            "Confidence": f"{float(h.get('confidence', 0.0)):.0%}",
                            "Status": h.get("status", "OPEN"),
                            "Prediction": h.get("description", ""),
                        }
                    )

            if all_cloud_hyps:
                st.markdown("**Active 7-Day Predictions (All Synced Stocks)**")
                st.dataframe(pd.DataFrame(all_cloud_hyps), use_container_width=True, hide_index=True)
            else:
                st.caption("No active 7-day event predictions across the fleet in the current cycle.")

    # Export / Download Controls (Works on both Local VPS & Streamlit Cloud)
    st.markdown("#### 📥 Export Briefing Artifacts")
    d1, d2, d3 = st.columns(3)
    md_path = os.path.join(diligence_dir, f"{selected_ticker}_briefing.md") if diligence_dir else ""
    html_path = os.path.join(diligence_dir, f"{selected_ticker}_diligence.html") if diligence_dir else ""

    if md_path and os.path.exists(md_path):
        with open(md_path, "r", encoding="utf-8") as f:
            md_content = f.read()
    else:
        md_content = _synthesize_markdown_fallback(selected_ticker, b)

    d1.download_button(
        f"📄 Download {selected_ticker} Markdown",
        md_content,
        file_name=f"{selected_ticker}_briefing.md",
        mime="text/markdown",
    )

    if html_path and os.path.exists(html_path):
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