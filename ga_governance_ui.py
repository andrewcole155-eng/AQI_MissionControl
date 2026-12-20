import html
import json
import os
import time
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import gspread
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytz
import streamlit as st

REDIS_GA_GATES_KEY = "aqi:control:ga_gates"

# --- Canonical Search Bounds & Static Defaults (Synced 1:1 with ga_risk_evolver.py & ALPACA_Trading_Bot_REAL_V11.py) ---
GA_GENE_BOUNDS = {
    "RATCHET_TIER1_MFE_R":          (0.45,  0.90),
    "CORE_RUNNER_TRIGGER_R":        (0.95,  1.50),
    "RATCHET_TIER3_TRAIL_OFFSET_R": (0.20,  0.55),
    "STAGNATION_DAYS":              (4,     10),
    "DEGRADED_HIGH_VOL_CONF_GATE":  (0.50,  0.53),  # Aligned with live <= 0.53 clamp
    "OPPOSITE_SIGNAL_EXIT_CONF":    (0.45,  0.70),
    "KELLY_MULT_MAX":               (1.10,  1.35),
    "LONG_CONF_GATE":               (0.43,  0.45),  # Aligned with live <= 0.45 clamp
    "BEAR_LONG_CONF_GATE":          (0.43,  0.50),  # Aligned with live <= 0.50 clamp
    "LONG_CAPITAL_WEIGHT":          (0.55,  1.00),
    "CFC_TRAIL_GAIN":               (0.00,  0.25),
    "CFC_TAU_SCALE":                (0.25,  2.50),
    "CFC_VOL_SENS":                 (-1.50, 1.50),
    "CFC_MOM_SENS":                 (-1.50, 1.50),
}

GA_STATIC_DEFAULTS = {
    "RATCHET_TIER1_MFE_R": 0.60,
    "CORE_RUNNER_TRIGGER_R": 1.10,
    "RATCHET_TIER2_MFE_R": 1.10,
    "RATCHET_TIER3_TRAIL_OFFSET_R": 0.30,
    "STAGNATION_DAYS": 7,
    "DEGRADED_HIGH_VOL_CONF_GATE": 0.52,
    "OPPOSITE_SIGNAL_EXIT_CONF": 0.55,
    "KELLY_MULT_MAX": 1.35,
    "LONG_CONF_GATE": 0.43,
    "BEAR_LONG_CONF_GATE": 0.46,
    "LONG_CAPITAL_WEIGHT": 1.00,
    "CFC_TRAIL_GAIN": 0.00,
    "CFC_TAU_SCALE": 1.00,
    "CFC_VOL_SENS": 0.00,
    "CFC_MOM_SENS": 0.00,
}


# ==============================================================================
# 1. GOOGLE SHEETS CLOUD BRIDGE, REDIS CONTROL PLANE & AUDIT TRAIL I/O
# ==============================================================================
def _get_gspread_client() -> gspread.Client:
    """Authenticates via st.secrets first, falling back to local config/google_creds.json or config dicts."""
    try:
        if "gcp_service_account" in st.secrets:
            return gspread.service_account_from_dict(dict(st.secrets["gcp_service_account"]))
    except Exception:
        pass

    root_dir = "/app" if os.path.exists("/app") else "/home/andrew/.ssh/Trading/Alpaca_V2"
    candidate_paths = (
        os.path.join(root_dir, "config", "google_creds.json"),
        "/app/config/google_creds.json",
        "config/google_creds.json",
        os.path.join(root_dir, "config", "config.json"),
        os.path.join(root_dir, "config", "config_Alpaca_REAL_V2.json"),
    )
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

    raise RuntimeError("No Google credentials found in st.secrets['gcp_service_account'] or config/google_creds.json.")

def _clamp_genes_to_live_bounds(genes: Dict[str, Any]) -> Dict[str, Any]:
    """Clamps candidate/incumbent genes to live V11.1 execution bounds before writing to control plane."""
    if not isinstance(genes, dict):
        return {}
    cleaned = dict(genes)
    for k, (lo, hi) in GA_GENE_BOUNDS.items():
        if k in cleaned and cleaned[k] is not None:
            val = float(np.clip(float(cleaned[k]), lo, hi))
            cleaned[k] = int(round(val)) if k == "STAGNATION_DAYS" else round(val, 3)
    if "RATCHET_TIER1_MFE_R" in cleaned and "CORE_RUNNER_TRIGGER_R" in cleaned:
        min_core = round(min(GA_GENE_BOUNDS["CORE_RUNNER_TRIGGER_R"][1], cleaned["RATCHET_TIER1_MFE_R"] + 0.15), 3)
        cleaned["CORE_RUNNER_TRIGGER_R"] = max(cleaned["CORE_RUNNER_TRIGGER_R"], min_core)
    if "LONG_CONF_GATE" in cleaned and "BEAR_LONG_CONF_GATE" in cleaned:
        cleaned["BEAR_LONG_CONF_GATE"] = max(cleaned["LONG_CONF_GATE"], cleaned["BEAR_LONG_CONF_GATE"])
    if "CORE_RUNNER_TRIGGER_R" in cleaned:
        cleaned["RATCHET_TIER2_MFE_R"] = cleaned["CORE_RUNNER_TRIGGER_R"]
    return cleaned


def _sync_active_gates_local_and_redis(
    promoted_payload: Optional[Dict[str, Any]],
    active_path: Optional[str] = None,
) -> None:
    """Non-fatally mirrors promoted/rolled-back GA gates to Redis (15m TTL) and local disk when running on VPS."""
    if promoted_payload and isinstance(promoted_payload.get("candidate_genes"), dict):
        promoted_payload["candidate_genes"] = _clamp_genes_to_live_bounds(promoted_payload["candidate_genes"])

    try:
        import redis

        for r_host in dict.fromkeys([os.environ.get("REDIS_HOST", "aqi-redis"), "127.0.0.1"]):
            try:
                r_client = redis.Redis(host=r_host, port=6379, db=0, decode_responses=True, socket_connect_timeout=1.5)
                if promoted_payload:
                    r_client.set(REDIS_GA_GATES_KEY, json.dumps(promoted_payload), ex=900)
                else:
                    # Explicit empty-gene sentinel triggers immediate next-cycle rollback in Trading Agent
                    r_client.set(REDIS_GA_GATES_KEY, '{"candidate_genes": {}}', ex=900)
                break
            except Exception:
                continue
    except Exception:
        pass

    if active_path:
        try:
            if promoted_payload:
                os.makedirs(os.path.dirname(active_path), exist_ok=True)
                tmp_p = f"{active_path}.{os.getpid()}.tmp"
                with open(tmp_p, "w", encoding="utf-8") as f:
                    json.dump(promoted_payload, f, indent=4)
                os.replace(tmp_p, active_path)
            elif os.path.exists(active_path):
                os.remove(active_path)
        except Exception:
            pass


def _load_latest_skip_record(candidate_path: str) -> Optional[Dict[str, Any]]:
    """Loads the most recent ga_skip_*.json record if the V11.1 <80 episode incubation gate is active."""
    search_dirs = []
    if candidate_path:
        search_dirs.append(os.path.join(os.path.dirname(candidate_path), "ga_history"))
    search_dirs.append("/tmp/ga_history")

    skip_files = []
    for d in dict.fromkeys(search_dirs):
        if os.path.isdir(d):
            for fn in os.listdir(d):
                if fn.startswith("ga_skip_") and fn.endswith(".json"):
                    skip_files.append(os.path.join(d, fn))
    if not skip_files:
        return None
    newest = max(skip_files, key=os.path.getmtime)
    try:
        with open(newest, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


@st.cache_data(ttl=15)
def load_ga_governance_bundle(candidate_path, active_path):
    """Loads Candidate (A1), Active Promoted (B1), Decision State (C1), Remote Run State (D1), and Audit Log."""
    candidate_data, active_data, decision_state, run_state, audit_df = None, None, None, None, pd.DataFrame()
    try:
        gc = _get_gspread_client()
        sh = gc.open("Angel_Bot_Logs")
        ws = sh.worksheet("GA_Governance")
        if ws.col_count < 4:
            ws.add_cols(4 - ws.col_count)
        row_vals = ws.row_values(1)
        if len(row_vals) >= 1 and row_vals[0].strip():
            candidate_data = json.loads(row_vals[0])
        if len(row_vals) >= 2 and row_vals[1].strip():
            active_data = json.loads(row_vals[1])
        if len(row_vals) >= 3 and row_vals[2].strip():
            decision_state = json.loads(row_vals[2])
        if len(row_vals) >= 4 and row_vals[3].strip():
            run_state = json.loads(row_vals[3])

        try:
            ws_audit = sh.worksheet("GA_Audit_Log")
            recs = ws_audit.get_all_records()
            if recs:
                audit_df = pd.DataFrame(recs)
        except gspread.exceptions.WorksheetNotFound:
            pass
    except Exception:
        pass

    # Local disk fallback / supplement
    if candidate_data is None and candidate_path and os.path.exists(candidate_path):
        try:
            with open(candidate_path, "r", encoding="utf-8") as f:
                candidate_data = json.load(f)
        except Exception:
            pass
    if active_data is None and active_path and os.path.exists(active_path):
        try:
            with open(active_path, "r", encoding="utf-8") as f:
                active_data = json.load(f)
        except Exception:
            pass

    return candidate_data, active_data, decision_state, run_state, audit_df


def _append_audit_record(sh, record_dict):
    """Appends an immutable decision row to the GA_Audit_Log worksheet."""
    headers = [
        "Timestamp_UTC", "Candidate_ID", "Reviewer", "System_Verdict",
        "Human_Decision", "Override", "OOS_Fitness", "OOS_Sortino",
        "OOS_MaxDD_Pct", "Rationale",
    ]
    try:
        ws_audit = sh.worksheet("GA_Audit_Log")
    except gspread.exceptions.WorksheetNotFound:
        ws_audit = sh.add_worksheet(title="GA_Audit_Log", rows="500", cols=str(len(headers)))
        ws_audit.append_row(headers)

    row = [record_dict.get(h, "") for h in headers]
    ws_audit.append_row(row, value_input_option="RAW")


def submit_governance_decision(
    candidate_payload,
    decision,
    reviewer,
    rationale,
    system_verdict,
    active_path: Optional[str] = None,
) -> Tuple[bool, str]:
    """Executes PROMOTE, HOLD, DECLINE, or ROLLBACK, syncs control plane, and logs to GA_Audit_Log."""
    now_iso = datetime.now(pytz.utc).isoformat()
    cand_id = (
        candidate_payload.get("candidate_id", f"GA-{candidate_payload.get('generated_at_utc', '')[:10]}")
        if candidate_payload
        else "STATIC_ROLLBACK"
    )
    oos = candidate_payload.get("oos_comparison", {}) if candidate_payload else {}
    e_st = oos.get("evolved_stats", {})

    is_override = (
        (decision == "PROMOTED" and system_verdict != "PROMOTE")
        or (decision == "DECLINED" and system_verdict == "PROMOTE")
    )

    try:
        gc = _get_gspread_client()
        sh = gc.open("Angel_Bot_Logs")
        try:
            ws = sh.worksheet("GA_Governance")
            if ws.col_count < 4:
                ws.add_cols(4 - ws.col_count)
        except gspread.exceptions.WorksheetNotFound:
            ws = sh.add_worksheet(title="GA_Governance", rows="5", cols="5")

        decision_meta = {
            "candidate_id": cand_id,
            "status": decision,
            "reviewer": reviewer,
            "rationale": rationale,
            "system_verdict": system_verdict,
            "is_override": is_override,
            "decided_at_utc": now_iso,
        }

        if decision == "PROMOTED":
            promoted_payload = json.loads(json.dumps(candidate_payload))
            promoted_payload["candidate_genes"] = _clamp_genes_to_live_bounds(promoted_payload.get("candidate_genes", {}))
            promoted_payload["promoted_at_utc"] = now_iso
            promoted_payload["promoted_via"] = "Mission_Control_Governance"
            promoted_payload["promoted_by"] = reviewer
            promoted_payload["promotion_rationale"] = rationale
            ws.update(range_name="B1", values=[[json.dumps(promoted_payload)]])
            ws.update(range_name="C1", values=[[json.dumps(decision_meta)]])
            _sync_active_gates_local_and_redis(promoted_payload, active_path=active_path)
        elif decision == "ROLLBACK":
            ws.update(range_name="B1", values=[[""]])
            ws.update(range_name="C1", values=[[json.dumps(decision_meta)]])
            _sync_active_gates_local_and_redis(None, active_path=active_path)
        else:
            ws.update(range_name="C1", values=[[json.dumps(decision_meta)]])

        _append_audit_record(sh, {
            "Timestamp_UTC": now_iso[:19],
            "Candidate_ID": cand_id,
            "Reviewer": reviewer,
            "System_Verdict": system_verdict,
            "Human_Decision": decision,
            "Override": "YES" if is_override else "NO",
            "OOS_Fitness": round(float(oos.get("evolved_fitness", 0.0)), 3),
            "OOS_Sortino": round(float(e_st.get("sortino", 0.0)), 3),
            "OOS_MaxDD_Pct": f"{float(e_st.get('max_dd', 0.0)) * 100:.2f}%",
            "Rationale": rationale or "Standard governance action",
        })
        load_ga_governance_bundle.clear()
        return True, f"Governance decision '{decision}' recorded for {cand_id} and logged to GA_Audit_Log."
    except Exception as e:
        return False, f"Governance write failed: {e}"


def trigger_remote_ga_evolution(reviewer, reset=False):
    """Queues (or resets) an on-demand ga_risk_evolver.py execution via GA_Governance!D1."""
    now_iso = datetime.now(pytz.utc).isoformat()
    req_id = f"REQ-{datetime.now(pytz.utc).strftime('%Y%m%d-%H%M%S')}"
    cmd_payload = (
        {
            "request_id": req_id,
            "status": "IDLE",
            "requested_by": reviewer,
            "requested_at_utc": now_iso,
            "message": "Manually reset to IDLE from Mission Control.",
        }
        if reset
        else {
            "request_id": req_id,
            "status": "REQUESTED",
            "requested_by": reviewer,
            "requested_at_utc": now_iso,
            "message": "Queued from Mission Control — awaiting scheduler watcher (<= 60s).",
        }
    )
    try:
        gc = _get_gspread_client()
        sh = gc.open("Angel_Bot_Logs")
        try:
            ws = sh.worksheet("GA_Governance")
            if ws.col_count < 4:
                ws.add_cols(4 - ws.col_count)
        except gspread.exceptions.WorksheetNotFound:
            ws = sh.add_worksheet(title="GA_Governance", rows="5", cols="5")

        ws.update(range_name="D1", values=[[json.dumps(cmd_payload)]])
        load_ga_governance_bundle.clear()
        action_word = "Reset D1 to IDLE" if reset else f"Queued remote GA evolution ({req_id})"
        return True, f"{action_word} → `{sh.url}`"
    except Exception as e:
        return False, f"Failed to write GA_Governance!D1: {type(e).__name__}: {e}"


# ==============================================================================
# 2. DETERMINISTIC CRITERIA MATRIX & EXPLAINABILITY ENGINE (ZERO LLM)
# ==============================================================================
def evaluate_criteria_and_explainability(ga_candidate, ga_active):
    """Deterministically builds the Portfolio Survival Criteria Matrix and executive explanation."""
    oos = ga_candidate.get("oos_comparison", {})
    train = ga_candidate.get("train_comparison", {})
    b_st = oos.get("baseline_stats", {})
    inc_st = oos.get("incumbent_stats", b_st)
    e_st = oos.get("evolved_stats", {})
    boot = ga_candidate.get("bootstrap_and_mc", {})
    sens = ga_candidate.get("parameter_sensitivity", {})

    has_incumbent = bool(ga_candidate.get("has_active_incumbent", False))
    bench_label = "Incumbent" if has_incumbent else "Base"

    b_fit = float(oos.get("baseline_fitness", 0.0))
    inc_fit = float(oos.get("incumbent_fitness", b_fit))
    e_fit = float(oos.get("evolved_fitness", 0.0))
    bench_fit = inc_fit if has_incumbent else b_fit

    b_roll = float(oos.get("baseline_rolling_fitness", 0.0))
    inc_roll = float(oos.get("incumbent_rolling_fitness", b_roll))
    e_roll = float(oos.get("evolved_rolling_fitness", 0.0))
    bench_roll = inc_roll if has_incumbent else b_roll

    bench_st = inc_st if has_incumbent else b_st
    bench_dd = float(bench_st.get("max_dd", 0.0))
    e_dd = float(e_st.get("max_dd", 0.0))
    e_pf = float(e_st.get("profit_factor", 0.0))
    e_trades = int(e_st.get("trades", 0))
    top2_share = float(e_st.get("top_2_profit_share", 0.0))
    pinned = ga_candidate.get("boundary_pinned_genes", [])
    is_fit = float(train.get("evolved_fitness", e_fit))

    has_v5_boot = bool(boot)
    prob_beats = float(boot.get("prob_beats_benchmark", 1.0 if not has_v5_boot else 0.0))
    mc_dd_95 = float(boot.get("mc_dd_95", 0.0))

    # --- Survival-First Hard Gates (evaluated against Active Benchmark) ---
    g1_pass = e_fit > (bench_fit + 0.05)
    dd_floor = max(bench_dd - 0.02, -0.20)
    g2_pass = (e_dd >= (bench_dd - 0.02)) and (abs(e_dd) <= 0.20)
    g3_pass = e_roll >= bench_roll
    g4_pass = e_pf >= 1.00
    g5_pass = (not has_v5_boot) or (mc_dd_95 >= -0.22)

    # --- Evidence & Advisory Checks ---
    sample_pass = e_trades >= 15
    boot_min_pass = (not has_v5_boot) or (prob_beats >= 0.55)
    boot_high_pass = (not has_v5_boot) or (prob_beats >= 0.70)
    adv_conc_pass = (top2_share == 0.0) or (top2_share <= 0.65)
    adv_pin_pass = len(pinned) < 2
    overfit_gap = is_fit - e_fit if train else 0.0
    adv_overfit_pass = (not train) or (overfit_gap <= 0.50)

    max_sens_drop = max((float(v.get("max_drop", 0.0)) for v in sens.values()), default=0.0) if sens else 0.0
    adv_sens_pass = (not sens) or (is_fit <= 0.2) or ((max_sens_drop / is_fit) <= 0.30)

    criteria = [
        {
            "Type": "HARD GATE",
            "Requirement": f"OOS Survival Fitness Lift (vs {bench_label})",
            "Candidate": f"{e_fit:.3f}",
            "Threshold": f"> {bench_fit + 0.05:.3f}",
            "Margin": f"{e_fit - (bench_fit + 0.05):+.3f}",
            "Status": "✅ PASS" if g1_pass else "❌ FAIL",
            "Consequence": "Rejects candidate",
        },
        {
            "Type": "HARD GATE",
            "Requirement": f"OOS Max DD Preservation (vs {bench_label})",
            "Candidate": f"{e_dd:.2%}",
            "Threshold": f">= {dd_floor:.2%} (Cap -20%)",
            "Margin": f"{(e_dd - dd_floor) * 100:+.2f}%",
            "Status": "✅ PASS" if g2_pass else "❌ FAIL",
            "Consequence": "Rejects candidate",
        },
        {
            "Type": "HARD GATE",
            "Requirement": f"Unseen OOS Rolling Fitness (vs {bench_label})",
            "Candidate": f"{e_roll:.3f}",
            "Threshold": f">= {bench_roll:.3f}",
            "Margin": f"{e_roll - bench_roll:+.3f}",
            "Status": "✅ PASS" if g3_pass else "❌ FAIL",
            "Consequence": "Rejects candidate",
        },
        {
            "Type": "HARD GATE",
            "Requirement": "Positive OOS Expectancy (Profit Factor)",
            "Candidate": f"{e_pf:.2f}",
            "Threshold": ">= 1.00",
            "Margin": f"{e_pf - 1.00:+.2f}",
            "Status": "✅ PASS" if g4_pass else "❌ FAIL",
            "Consequence": "Rejects negative-edge candidate",
        },
        {
            "Type": "HARD GATE",
            "Requirement": "Monte Carlo DD95 Stress Floor",
            "Candidate": f"{mc_dd_95:.2%}" if has_v5_boot else "Legacy JSON (N/A)",
            "Threshold": ">= -22.00%",
            "Margin": f"{(mc_dd_95 - (-0.22)) * 100:+.2f}%" if has_v5_boot else "N/A",
            "Status": "✅ PASS" if g5_pass else "❌ FAIL",
            "Consequence": "Rejects fragile tail-sequence risk",
        },
        {
            "Type": "EVIDENCE",
            "Requirement": "Paired Bootstrap Win Probability",
            "Candidate": f"{prob_beats:.1%}" if has_v5_boot else "Legacy JSON (N/A)",
            "Threshold": ">= 70% (Promote) / >= 55% (Hold)",
            "Margin": f"{(prob_beats - 0.70) * 100:+.1f}%" if has_v5_boot else "N/A",
            "Status": "✅ PASS" if boot_high_pass else ("⚠️ REVIEW" if boot_min_pass else "🟠 LOW EVID"),
            "Consequence": "Holds or marks Insufficient Evidence",
        },
        {
            "Type": "EVIDENCE",
            "Requirement": "OOS Statistical Sample Size",
            "Candidate": f"{e_trades} trades",
            "Threshold": ">= 15 OOS trades",
            "Margin": f"{e_trades - 15:+d} trades",
            "Status": "✅ PASS" if sample_pass else "🟠 LOW EVID",
            "Consequence": "Marks Insufficient Evidence",
        },
        {
            "Type": "ADVISORY",
            "Requirement": "IS-to-OOS Generalisation Gap",
            "Candidate": f"{overfit_gap:+.2f}" if train else "N/A",
            "Threshold": "<= +0.50 fitness drop",
            "Margin": f"{0.50 - overfit_gap:+.2f}" if train else "N/A",
            "Status": "✅ PASS" if adv_overfit_pass else "⚠️ REVIEW",
            "Consequence": "Flags overfitting -> Hold",
        },
        {
            "Type": "ADVISORY",
            "Requirement": "Top-2 Trade Profit Concentration",
            "Candidate": f"{top2_share:.0%}" if top2_share > 0 else "N/A",
            "Threshold": "<= 65% of gross profit",
            "Margin": f"{(0.65 - top2_share) * 100:+.1f}%" if top2_share > 0 else "N/A",
            "Status": "✅ PASS" if adv_conc_pass else "⚠️ REVIEW",
            "Consequence": "Flags outlier reliance -> Hold",
        },
        {
            "Type": "ADVISORY",
            "Requirement": "Parameter Sensitivity & Wall Pinning",
            "Candidate": f"{len(pinned)} pinned | -{max_sens_drop:.2f} max drop",
            "Threshold": "< 2 walls & <= 30% IS drop",
            "Margin": f"{1 - len(pinned):+d} walls",
            "Status": "✅ PASS" if (adv_pin_pass and adv_sens_pass) else "⚠️ REVIEW",
            "Consequence": "Flags sharp optimum -> Hold",
        },
    ]

    hard_total = sum(1 for c in criteria if c["Type"] == "HARD GATE")
    hard_passed = sum(1 for c in criteria if c["Type"] == "HARD GATE" and "PASS" in c["Status"])
    hard_failed = hard_total - hard_passed
    adv_reviews = sum(1 for c in criteria if "REVIEW" in c["Status"] or "LOW EVID" in c["Status"])

    payload_verdict = str(ga_candidate.get("governance_verdict", "")).strip().upper()
    if payload_verdict in ("PROMOTE", "HOLD FOR VALIDATION", "INSUFFICIENT EVIDENCE", "REJECT"):
        verdict = payload_verdict
    elif hard_failed > 0:
        verdict = "REJECT"
    elif not sample_pass or not boot_min_pass:
        verdict = "INSUFFICIENT EVIDENCE"
    elif adv_reviews > 0 or not boot_high_pass:
        verdict = "HOLD FOR VALIDATION"
    else:
        verdict = "PROMOTE"

    if e_trades >= 25 and prob_beats >= 0.70:
        confidence_label = "🟢 HIGH"
    elif e_trades >= 15 and prob_beats >= 0.55:
        confidence_label = "🟡 MODERATE"
    else:
        confidence_label = "🔴 LOW (Small Sample / Noise)"

    strengths = []
    if e_fit > bench_fit:
        strengths.append(
            f"OOS fitness beat {bench_label} ({bench_fit:.3f} → {e_fit:.3f}, "
            f"Sortino {float(e_st.get('sortino', 0)):.2f}, Calmar {float(e_st.get('calmar', 0)):.2f})"
        )
    if has_v5_boot and prob_beats >= 0.60:
        strengths.append(f"paired bootstrap beats {bench_label} in {prob_beats:.0%} of resamples (MC DD95: {mc_dd_95:.2%})")
    if e_dd > bench_dd:
        strengths.append(f"max MTM drawdown improved from {bench_dd:.2%} to {e_dd:.2%}")

    risks = list(ga_candidate.get("rejection_reasons", [])) + list(ga_candidate.get("advisory_flags", []))
    why_promote = "; ".join(strengths) if strengths else f"No material out-of-sample improvement over {bench_label}."
    what_wrong = "; ".join(risks) if risks else "No critical fragility flags detected; monitor live fill slippage and heat cap utilization."

    return {
        "verdict": verdict,
        "criteria_df": pd.DataFrame(criteria),
        "hard_passed": hard_passed,
        "hard_total": hard_total,
        "hard_failed": hard_failed,
        "adv_reviews": adv_reviews,
        "confidence": confidence_label,
        "why_promote": why_promote,
        "what_wrong": what_wrong,
    }


# ==============================================================================
# 3. PLOTLY VISUALISATION BUILDERS
# ==============================================================================
def build_gene_bounds_dumbbell(cand_genes, active_genes):
    """Plots each gene's position within its V11.1 search bounds (Default vs Active vs Candidate)."""
    fig = go.Figure()
    gene_names = list(GA_GENE_BOUNDS.keys())

    for g in gene_names:
        lo, hi = GA_GENE_BOUNDS[g]
        span = max(hi - lo, 1e-6)
        norm = lambda v, _lo=lo, _sp=span: float(np.clip(((float(v) - _lo) / _sp) * 100.0, 0.0, 100.0))

        b_v = GA_STATIC_DEFAULTS[g]
        a_v = active_genes.get(g, b_v) if active_genes else b_v
        c_v = cand_genes.get(g, a_v) if cand_genes else a_v

        fig.add_trace(go.Scatter(
            x=[0, 100], y=[g, g], mode="lines",
            line=dict(color="#3a3a3a", width=6), showlegend=False, hoverinfo="skip"
        ))
        fig.add_trace(go.Scatter(
            x=[norm(a_v), norm(c_v)], y=[g, g], mode="lines",
            line=dict(color="#00ff41", width=3), showlegend=False, hoverinfo="skip"
        ))

    def _add_pts(label, vals_dict, color, symbol, size):
        xs, texts = [], []
        for g in gene_names:
            lo, hi = GA_GENE_BOUNDS[g]
            v = vals_dict.get(g, GA_STATIC_DEFAULTS[g])
            pct = float(np.clip(((float(v) - lo) / max(hi - lo, 1e-6)) * 100.0, 0.0, 100.0))
            xs.append(pct)
            texts.append(f"{g}<br>{label}: {v} (V11.1 Range: {lo}–{hi})")
        fig.add_trace(go.Scatter(
            x=xs, y=gene_names, mode="markers", name=label,
            marker=dict(color=color, size=size, symbol=symbol, line=dict(color="#111", width=1)),
            hovertext=texts, hoverinfo="text"
        ))

    _add_pts("Static Default", GA_STATIC_DEFAULTS, "#888888", "circle", 9)
    if active_genes:
        _add_pts("Active Incumbent", active_genes, "#569cd6", "square", 10)
    if cand_genes:
        _add_pts("Staged Candidate", cand_genes, "#00ff41", "diamond", 13)

    fig.add_vline(x=2, line_dash="dot", line_color="#ffb000", opacity=0.4)
    fig.add_vline(x=98, line_dash="dot", line_color="#ffb000", opacity=0.4)
    fig.update_layout(
        title=dict(text="Gene Position Within V11.1 Search Bounds (0% = Lower Wall, 100% = Upper Wall)", y=0.96),
        xaxis=dict(title="Normalized Position in Search Space (%)", range=[-5, 105], gridcolor="#333"),
        yaxis=dict(autorange="reversed", gridcolor="#2a2a2a"),
        height=460, margin=dict(l=10, r=10, t=65, b=30),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cccccc"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )
    return fig


def build_oos_equity_chart(oos_curves, has_incumbent):
    fig = go.Figure()
    base_eq = oos_curves.get("baseline_equity", [])
    inc_eq = oos_curves.get("incumbent_equity", [])
    evo_eq = oos_curves.get("evolved_equity", [])

    if base_eq:
        fig.add_trace(go.Scatter(y=[(x - 1) * 100 for x in base_eq], mode="lines+markers", name="Static Baseline", line=dict(color="#888888", dash="dot", width=2)))
    if has_incumbent and inc_eq:
        fig.add_trace(go.Scatter(y=[(x - 1) * 100 for x in inc_eq], mode="lines+markers", name="Active Incumbent", line=dict(color="#569cd6", width=2.5)))
    if evo_eq:
        fig.add_trace(go.Scatter(y=[(x - 1) * 100 for x in evo_eq], mode="lines+markers", name="Staged Candidate", line=dict(color="#00ff41", width=3)))

    fig.add_hline(y=0, line_dash="dash", line_color="rgba(255,255,255,0.3)")
    fig.update_layout(
        title=dict(text="Out-of-Sample Cumulative Equity Replay (%)", y=0.96),
        xaxis=dict(title="OOS Trading Days (Daily MTM)", gridcolor="#333"),
        yaxis=dict(title="Cumulative Return (%)", gridcolor="#333"),
        height=320, margin=dict(l=10, r=10, t=65, b=30),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cccccc"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )
    return fig


def build_rolling_folds_chart(rolling_folds, has_incumbent):
    fig = go.Figure()
    b_f = rolling_folds.get("baseline", [])
    i_f = rolling_folds.get("incumbent", [])
    e_f = rolling_folds.get("evolved", [])
    labels = [f["fold"] for f in e_f]

    if b_f:
        fig.add_trace(go.Bar(x=labels, y=[f["fitness"] for f in b_f], name="Static Baseline", marker_color="#666666"))
    if has_incumbent and i_f:
        fig.add_trace(go.Bar(x=labels, y=[f["fitness"] for f in i_f], name="Active Incumbent", marker_color="#569cd6"))
    if e_f:
        fig.add_trace(go.Bar(x=labels, y=[f["fitness"] for f in e_f], name="Staged Candidate", marker_color="#00ff41"))

    fig.add_hline(y=0, line_dash="dash", line_color="white")
    fig.update_layout(
        title=dict(text="Chronological Walk-Forward Fitness Dispersion", y=0.96),
        barmode="group", height=310, margin=dict(l=10, r=10, t=65, b=30),
        yaxis=dict(title="Fold Fitness", gridcolor="#333"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cccccc"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )
    return fig


def build_sensitivity_chart(sensitivity_dict):
    genes = list(sensitivity_dict.keys())
    drops = [float(sensitivity_dict[g].get("max_drop", 0.0)) for g in genes]
    colors_bar = ["#ff4b4b" if d > 0.30 else ("#ffb000" if d > 0.12 else "#00ff41") for d in drops]

    fig = go.Figure(go.Bar(
        y=genes, x=drops, orientation="h", marker_color=colors_bar,
        text=[f"-{d:.3f}" for d in drops], textposition="outside"
    ))
    fig.update_layout(
        title="Local Parameter Fragility (Max Train Fitness Drop at ±10% Perturbation)",
        xaxis=dict(title="Worst-Case Fitness Drop (Lower = Flatter Optimum)", gridcolor="#333"),
        yaxis=dict(autorange="reversed"),
        height=430, margin=dict(l=10, r=40, t=40, b=30),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cccccc")
    )
    return fig


def build_evolution_convergence_chart(evo_telemetry):
    gens = evo_telemetry.get("generations", [])
    if not gens:
        return None
    df_g = pd.DataFrame(gens)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_g["gen"], y=df_g["best"], mode="lines+markers", name="Best Fitness", line=dict(color="#00ff41", width=2.5)))
    fig.add_trace(go.Scatter(x=df_g["gen"], y=df_g["median"], mode="lines", name="Median Fitness", line=dict(color="#569cd6", dash="dot", width=2)))
    fig.update_layout(
        title=dict(text=f"GA Convergence ({evo_telemetry.get('unique_evals', 0)} Unique Evals | {evo_telemetry.get('cache_hits', 0)} Cache Hits)", y=0.96),
        xaxis=dict(title="Generation", gridcolor="#333"),
        yaxis=dict(title="Train Survival Fitness", gridcolor="#333"),
        height=250, margin=dict(l=10, r=10, t=55, b=30),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cccccc"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )
    return fig


def build_return_distribution_chart(oos_curves):
    fig = go.Figure()
    b_r = [x * 100 for x in oos_curves.get("baseline_trade_returns", [])]
    e_r = [x * 100 for x in oos_curves.get("evolved_trade_returns", [])]

    if b_r:
        fig.add_trace(go.Box(x=b_r, name="Static Baseline", boxpoints="all", jitter=0.3, marker_color="#888888"))
    if e_r:
        fig.add_trace(go.Box(x=e_r, name="Staged Candidate", boxpoints="all", jitter=0.3, marker_color="#00ff41"))

    fig.add_vline(x=0, line_dash="dash", line_color="white")
    fig.update_layout(
        title="OOS Per-Trade Return Distribution (% Equity Impact per Trade)",
        xaxis=dict(title="Single-Trade Portfolio Return (%)", gridcolor="#333"),
        height=270, margin=dict(l=10, r=10, t=40, b=30),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cccccc"), showlegend=False
    )
    return fig


# ==============================================================================
# 4. MAIN RENDER ENTRYPOINT FOR MISSION CONTROL (TAB 6)
# ==============================================================================
def render_ga_governance_panel(candidate_path, active_path):
    st.markdown("### 🧬 Institutional GA Risk Gate Governance")
    ga_candidate, ga_active, decision_state, run_state, audit_df = load_ga_governance_bundle(candidate_path, active_path)

    # --------------------------------------------------------------------------
    # 0. ON-DEMAND REMOTE GA EVOLVER TRIGGER (VIA GA_Governance!D1)
    # --------------------------------------------------------------------------
    run_status = str((run_state or {}).get("status", "IDLE")).upper()
    is_busy = run_status in ("REQUESTED", "RUNNING")

    r_col1, r_col2, r_col3 = st.columns([1.4, 0.8, 2.8])
    with r_col1:
        if st.button(
            "⏳ Evolution Running..." if is_busy else "🧬 Run GA Evolver Now",
            disabled=is_busy,
            key="ga_remote_run_btn",
            width="stretch",
        ):
            ok, msg = trigger_remote_ga_evolution(st.session_state.get("ga_reviewer_input", "Andrew Cole"))
            st.session_state["ga_run_feedback"] = (ok, msg)
            if ok:
                st.rerun()
    with r_col2:
        if is_busy and st.button("🔄 Reset D1", key="ga_reset_d1_btn", width="stretch"):
            ok, msg = trigger_remote_ga_evolution(st.session_state.get("ga_reviewer_input", "Andrew Cole"), reset=True)
            st.session_state["ga_run_feedback"] = (ok, msg)
            if ok:
                st.rerun()
    with r_col3:
        if run_state:
            badge_map = {
                "REQUESTED": "🟡",
                "RUNNING": "🔵",
                "COMPLETED": "🟢",
                "SKIPPED_INCUBATION": "⏸️",
                "IDLE": "⚪",
                "TIMEOUT": "⏱️",
                "FAILED": "🔴",
            }
            badge = badge_map.get(run_status, "🔴")
            ts_ref = run_state.get("completed_at_utc") or run_state.get("started_at_utc") or run_state.get("requested_at_utc", "")
            st.caption(f"{badge} **Remote Evolver Status ({run_status}):** {run_state.get('message', '')} `{str(ts_ref)[:19]}`")
        else:
            st.caption("Triggers `optimization/ga_risk_evolver.py` via `GA_Governance!D1` without opening VS Code.")

    if "ga_run_feedback" in st.session_state:
        fb_ok, fb_msg = st.session_state["ga_run_feedback"]
        if fb_ok:
            st.success(fb_msg)
        else:
            st.error(fb_msg)

    if not ga_candidate and not ga_active:
        skip_rec = _load_latest_skip_record(candidate_path)
        if skip_rec:
            ep_done = int(skip_rec.get("episodes_evaluated", 0))
            ep_req = int(skip_rec.get("min_episodes_required", 80))
            st.info(
                f"⏸️ **V11.1 Incubation Gate Active ({ep_done} / {ep_req} active-universe episodes since "
                f"`{skip_rec.get('start_floor', '2026-10-26')}`).** "
                f"Bot is operating on static V11.1 defaults (`0.43` Base / `0.46` Bear / `0.52` Degraded) until "
                f"{max(0, ep_req - ep_done)} more closed episodes accumulate."
            )
        else:
            st.info("No GA candidate or active risk gate payload found in `GA_Governance!A1/B1`. Click **Run GA Evolver Now** above to generate one.")
        st.divider()
        return

    active_genes = ga_active.get("candidate_genes", {}) if ga_active else {}
    cand_genes = ga_candidate.get("candidate_genes", {}) if ga_candidate else {}
    is_synced = bool(
        ga_candidate and ga_active
        and _clamp_genes_to_live_bounds(active_genes) == _clamp_genes_to_live_bounds(cand_genes)
    )
    cand_id = ga_candidate.get("candidate_id", f"GA-{ga_candidate.get('generated_at_utc', 'N/A')[:10]}") if ga_candidate else "ACTIVE-ONLY"

    eval_res = evaluate_criteria_and_explainability(ga_candidate or ga_active, ga_active)
    verdict = eval_res["verdict"]
    verdict_color = (
        "#00ff41" if verdict == "PROMOTE"
        else ("#ff4b4b" if verdict in ("REJECT", "DECLINE") else "#ffb000")
    )

    # --------------------------------------------------------------------------
    # A. CANDIDATE EXECUTIVE DECISION PANEL & DETERMINISTIC EXPLAINABILITY
    # --------------------------------------------------------------------------
    ex_left, ex_right = st.columns([1.3, 2.7])
    with ex_left:
        sync_badge = "🟢 LIVE & SYNCED" if is_synced else ("🟡 STAGED (UNPROMOTED)" if ga_candidate else "🔵 ACTIVE ONLY")
        prior_dec = decision_state.get("status") if (decision_state and decision_state.get("candidate_id") == cand_id) else "PENDING REVIEW"

        st.markdown(f"""
        <div style="background:#181818; border:1px solid #333; border-left:5px solid {verdict_color}; border-radius:8px; padding:14px;">
            <div style="font-size:11px; color:#888; font-family:monospace;">CANDIDATE ID: {html.escape(str(cand_id))}</div>
            <div style="font-size:22px; font-weight:bold; color:{verdict_color}; margin:4px 0;">{html.escape(str(verdict))}</div>
            <div style="font-size:12px; color:#ccc; margin-bottom:8px;">
                <strong>Production Sync:</strong> {sync_badge}<br>
                <strong>Human Status:</strong> {html.escape(str(prior_dec))}<br>
                <strong>Evidence Confidence:</strong> {html.escape(str(eval_res['confidence']))}<br>
                <strong>Gates:</strong> {eval_res['hard_passed']}/{eval_res['hard_total']} Hard Passed &nbsp;|&nbsp; {eval_res['adv_reviews']} Advisory
            </div>
        </div>
        """, unsafe_allow_html=True)

    with ex_right:
        src_obj = ga_candidate or ga_active
        purged_n = src_obj.get("purged_train_windows", 0)
        runners_n = src_obj.get("train_runners_count", "N/A")
        cfc_status = "ENABLED" if src_obj.get("cfc_evolution_enabled", False) else "FROZEN / STATIC"
        st.markdown(f"""
        <div style="background:#1e1e1e; border:1px solid #333; border-radius:8px; padding:14px; height:100%;">
            <div style="font-size:13px; font-weight:bold; color:#569cd6; margin-bottom:6px;">
                🧠 DETERMINISTIC DECISION EXPLAINABILITY (ZERO-LLM RULE ENGINE)
            </div>
            <div style="font-size:12.5px; color:#ddd; line-height:1.55;">
                <strong>1. Why promote:</strong> {html.escape(str(eval_res['why_promote']))}<br>
                <strong>2. What could go wrong:</strong> {html.escape(str(eval_res['what_wrong']))}<br>
                <strong>3. Evidence basis:</strong> <strong>{src_obj.get('episodes_evaluated', 0)}</strong> Neo4j episodes
                (<strong>{src_obj.get('train_windows', 0)}</strong> Train / <strong>{purged_n}</strong> Purged / <strong>{src_obj.get('oos_windows', 0)}</strong> OOS |
                Runners: <strong>{html.escape(str(runners_n))}</strong> | CfC: <strong>{cfc_status}</strong>).
            </div>
        </div>
        """, unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # B. GOVERNANCE CRITERIA & EVIDENCE MATRIX
    # --------------------------------------------------------------------------
    with st.expander("📋 Governance Criteria & Evidence Matrix (Hard Gates & Advisory Checks)", expanded=(not is_synced)):
        st.dataframe(eval_res["criteria_df"], width="stretch", hide_index=True)

    # --------------------------------------------------------------------------
    # C. THREE-TAB ANALYTICAL DRILL-DOWN
    # --------------------------------------------------------------------------
    g_tab1, g_tab2, g_tab3 = st.tabs([
        "📊 Candidate vs. Incumbent & Baseline",
        "🧪 Robustness & Generalisation",
        "⚠️ Risk, Failure & Return Distribution",
    ])

    src_payload = ga_candidate or ga_active or {}
    oos = src_payload.get("oos_comparison", {})
    b_st = oos.get("baseline_stats", {})
    e_st = oos.get("evolved_stats", {})
    has_inc = bool(src_payload.get("has_active_incumbent", False))
    oos_curves = src_payload.get("oos_curves", {})

    with g_tab1:
        inc_st = oos.get("incumbent_stats", b_st)
        ref_st = inc_st if has_inc else b_st
        ref_fit = float(oos.get("incumbent_fitness", oos.get("baseline_fitness", 0.0))) if has_inc else float(oos.get("baseline_fitness", 0.0))
        ref_roll = float(oos.get("incumbent_rolling_fitness", oos.get("baseline_rolling_fitness", 0.0))) if has_inc else float(oos.get("baseline_rolling_fitness", 0.0))
        ref_tag = "vs Inc" if has_inc else "vs Base"

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("OOS Fitness", f"{oos.get('evolved_fitness', 0.0):.3f}", f"{oos.get('evolved_fitness', 0.0) - ref_fit:+.3f} {ref_tag}")
        m2.metric("OOS Sortino", f"{e_st.get('sortino', 0.0):.3f}", f"{e_st.get('sortino', 0.0) - ref_st.get('sortino', 0.0):+.3f} {ref_tag}")
        m3.metric("OOS Max Drawdown", f"{e_st.get('max_dd', 0.0):.2%}", f"{(e_st.get('max_dd', 0.0) - ref_st.get('max_dd', 0.0)) * 100:+.2f}% {ref_tag}")
        m4.metric("Profit Factor", f"{e_st.get('profit_factor', 0.0):.2f}", f"Win Rate: {e_st.get('win_rate', 0.0):.0%}", delta_color="off")
        m5.metric("Rolling OOS Fit", f"{oos.get('evolved_rolling_fitness', 0.0):.3f}", f"{oos.get('evolved_rolling_fitness', 0.0) - ref_roll:+.3f} {ref_tag}")

        c_cmp1, c_cmp2 = st.columns([1.2, 1.3])
        with c_cmp1:
            if oos_curves.get("evolved_equity"):
                st.plotly_chart(build_oos_equity_chart(oos_curves, has_inc), width="stretch")
            else:
                st.info("Re-run `ga_risk_evolver.py` to populate OOS equity curve overlays.")
        with c_cmp2:
            st.plotly_chart(build_gene_bounds_dumbbell(cand_genes, active_genes), width="stretch")

        gene_rows = []
        for k, s_v in GA_STATIC_DEFAULTS.items():
            a_v = active_genes.get(k, s_v) if ga_active else s_v
            c_v = cand_genes.get(k, None)
            if c_v is None and k == "RATCHET_TIER2_MFE_R" and "CORE_RUNNER_TRIGGER_R" in cand_genes:
                c_v = cand_genes["CORE_RUNNER_TRIGGER_R"]
            gene_rows.append({
                "Risk Parameter": k,
                "Static Default (V11.1)": s_v,
                "Active Live": a_v,
                "Staged Candidate": c_v if c_v is not None else "—",
                "Delta (Cand vs Live)": f"{float(c_v) - float(a_v):+.3f}" if c_v is not None else "—",
                "Delta (Cand vs Static)": f"{float(c_v) - float(s_v):+.3f}" if c_v is not None else "—",
            })
        st.dataframe(pd.DataFrame(gene_rows), width="stretch", hide_index=True)

    with g_tab2:
        train = src_payload.get("train_comparison", {})
        r_folds = src_payload.get("rolling_folds", {})
        sens = src_payload.get("parameter_sensitivity", {})
        evo_tel = src_payload.get("evolution_telemetry", {})

        rc1, rc2, rc3 = st.columns(3)
        if train:
            is_f = float(train.get("evolved_fitness", 0.0))
            oo_f = float(oos.get("evolved_fitness", 0.0))
            rc1.metric("In-Sample (Train) Fitness", f"{is_f:.3f}", f"Base IS: {train.get('baseline_fitness', 0.0):.3f}", delta_color="off")
            rc2.metric("Out-of-Sample Fitness", f"{oo_f:.3f}", f"IS→OOS Gap: {oo_f - is_f:+.3f}", delta_color="normal" if (is_f - oo_f) <= 0.50 else "inverse")
            rc3.metric("Unseen OOS Fold Std", f"{oos.get('evolved_rolling_std', 0.0):.3f}", f"Base Std: {oos.get('baseline_rolling_std', 0.0):.3f}", delta_color="off")

        g_rob1, g_rob2 = st.columns(2)
        with g_rob1:
            if r_folds.get("evolved"):
                st.plotly_chart(build_rolling_folds_chart(r_folds, has_inc), width="stretch")
            else:
                st.info("Re-run `ga_risk_evolver.py` to populate unseen OOS fold dispersion.")
        with g_rob2:
            if sens:
                st.plotly_chart(build_sensitivity_chart(sens), width="stretch")
            else:
                st.info("Re-run `ga_risk_evolver.py` to populate ±10% parameter sensitivity diagnostics.")

        if evo_tel and evo_tel.get("generations"):
            fig_conv = build_evolution_convergence_chart(evo_tel)
            if fig_conv:
                st.plotly_chart(fig_conv, width="stretch")

    with g_tab3:
        cvar_e = e_st.get("cvar_95_daily", e_st.get("cvar_95_trade", 0.0))
        cvar_b = b_st.get("cvar_95_daily", b_st.get("cvar_95_trade", 0.0))
        cvar_label = "Daily CVaR (95%)" if "cvar_95_daily" in e_st else "Trade CVaR (95%)"

        dd_dur_e = e_st.get("max_dd_duration_days", e_st.get("max_dd_duration_trades", 0))
        dd_unit = "d" if "max_dd_duration_days" in e_st else "tr"
        boot = src_payload.get("bootstrap_and_mc", {})

        rk1, rk2, rk3, rk4, rk5 = st.columns(5)
        rk1.metric("MC DD95 / Peak Heat", f"{boot.get('mc_dd_95', 0.0):.2%}", f"Heat: {e_st.get('peak_heat_pct', 0.0):.1%} | MaxLoss: {e_st.get('max_consecutive_losses', 0)}", delta_color="off")
        rk2.metric("Long / Short PF", f"{e_st.get('long_pf', 0.0):.2f} / {e_st.get('short_pf', 0.0):.2f}", f"Worst Trade: {e_st.get('worst_trade_ret', 0.0):.2%}", delta_color="off")
        rk3.metric(cvar_label, f"{cvar_e:.2%}", f"Base: {cvar_b:.2%}", delta_color="off")
        rk4.metric("Bootstrap Win Prob", f"{boot.get('prob_beats_benchmark', 0.0):.0%}" if boot else "N/A", f"Top-2 Share: {e_st.get('top_2_profit_share', 0.0):.0%}", delta_color="off")
        rk5.metric("Max DD Duration", f"{dd_dur_e} {dd_unit}", f"Ulcer: {e_st.get('ulcer_index', 0.0):.2%} | GB: {e_st.get('avg_giveback_r', 0.0):.2f}R", delta_color="off")

        regime_exp = e_st.get("regime_expectancy", {})
        if regime_exp:
            st.caption("**OOS Per-Trade Expectancy by SPY Regime:** " + " &nbsp;|&nbsp; ".join(f"`{k}`: {v:+.2%}" for k, v in regime_exp.items()))

        if oos_curves.get("evolved_trade_returns"):
            st.plotly_chart(build_return_distribution_chart(oos_curves), width="stretch")
        else:
            st.info("Re-run `ga_risk_evolver.py` to populate OOS trade return distribution plots.")

    # --------------------------------------------------------------------------
    # D. HUMAN-IN-THE-LOOP GOVERNANCE CONSOLE & AUDIT TRAIL
    # --------------------------------------------------------------------------
    st.markdown("#### ⚖️ Human-in-the-Loop Governance Action")
    act_c1, act_c2, act_c3 = st.columns([1.2, 1.3, 2.5])
    with act_c1:
        reviewer_name = st.text_input("Reviewer", value="Andrew Cole", key="ga_reviewer_input")
    with act_c2:
        default_idx = 0 if verdict == "PROMOTE" else (
            2 if verdict in ("REJECT", "DECLINE") else 1
        )
        action_choice = st.radio(
            "Governance Decision",
            ["PROMOTE", "HOLD FOR REVIEW", "DECLINE"],
            index=default_idx,
            horizontal=True,
            key="ga_decision_radio"
        )
    with act_c3:
        is_override_choice = (
            (action_choice == "PROMOTE" and verdict != "PROMOTE")
            or (action_choice == "DECLINE" and verdict == "PROMOTE")
        )
        rationale_label = "Decision Rationale (REQUIRED — Overriding System Verdict)" if is_override_choice else "Decision Rationale (Optional Audit Note)"
        rationale_txt = st.text_input(rationale_label, placeholder="Document key evidence or risk justification...", key="ga_rationale_input")

    confirm_promo = True
    if action_choice == "PROMOTE":
        confirm_promo = st.checkbox(
            "I confirm I have reviewed OOS robustness, drawdown, and risk concentration, and authorize live hot-reload via `GA_Governance!B1`.",
            value=False,
            key="ga_confirm_promo_chk"
        )

    b_col1, b_col2, b_col3 = st.columns([1.5, 1.5, 3])
    with b_col1:
        submit_disabled = (not ga_candidate) or (action_choice == "PROMOTE" and (is_synced or not confirm_promo))
        if st.button(f"✅ Submit: {action_choice}", type="primary", disabled=submit_disabled, key="ga_submit_decision_btn", width="stretch"):
            if is_override_choice and len(rationale_txt.strip()) < 8:
                st.error("Mandatory rationale (min 8 characters) is required when overriding the governance recommendation.")
            else:
                mapped = "PROMOTED" if action_choice == "PROMOTE" else ("HELD" if action_choice == "HOLD FOR REVIEW" else "DECLINED")
                ok, msg = submit_governance_decision(
                    ga_candidate,
                    mapped,
                    reviewer_name.strip() or "Reviewer",
                    rationale_txt.strip(),
                    verdict,
                    active_path=active_path,
                )
                if ok:
                    st.success(msg)
                    time.sleep(0.8)
                    st.rerun()
                else:
                    st.error(msg)

    with b_col2:
        if st.button("⏪ Rollback to Static Defaults", disabled=(not ga_active), key="ga_rollback_btn", width="stretch"):
            ok, msg = submit_governance_decision(
                ga_active,
                "ROLLBACK",
                reviewer_name.strip() or "Reviewer",
                rationale_txt.strip() or "Manual rollback to static V11.1 defaults",
                verdict,
                active_path=active_path,
            )
            if ok:
                st.warning(msg)
                time.sleep(0.8)
                st.rerun()
            else:
                st.error(msg)

    with b_col3:
        st.caption(
            "Promotions write to `Angel_Bot_Logs → GA_Governance!B1` (+ Redis `aqi:control:ga_gates`) and hot-reload into "
            "`ALPACA_Trading_Bot_REAL_V11.py` within 5 minutes. All decisions log to `GA_Audit_Log`."
        )

    with st.expander("📜 Historical Governance Audit Trail (`GA_Audit_Log`)", expanded=False):
        if not audit_df.empty:
            st.dataframe(audit_df.iloc[::-1], width="stretch", hide_index=True)
        else:
            st.caption("No governance decisions logged yet. Your next Promote, Hold, Decline, or Rollback will initialize `GA_Audit_Log`.")

    st.divider()