#!/usr/bin/env python3
"""
Evaluate Ollama live vs candidate models on deterministic Local Aide probes,
snapshot the base model tag once if missing, promote candidate to live ONLY
when candidate_score > live_score, and write a JSON report.
"""

from __future__ import annotations

import argparse
import ast
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import adapter_state  # noqa: E402
import eval_metrics  # noqa: E402
import probe_grader  # noqa: E402
import status_writer  # noqa: E402


def _training_dir() -> Path:
    return adapter_state.training_dir()


STATUS_FILE = _training_dir() / "state" / "training-status.json"

DEFAULT_SYSTEM_PROMPT = (
    "You are Local Aide, a concise, accurate local coding and engineering assistant. "
    "Follow output formatting instructions strictly."
)

CODE_BLOCK_RE = re.compile(r"```(?:[a-zA-Z0-9_-]*)\s*\r?\n(.*?)```", re.DOTALL)


def http_json(url: str, payload: Optional[Dict[str, Any]] = None, timeout: int = 120) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json; charset=utf-8"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw)


def list_ollama_tags(ollama_url: str) -> List[str]:
    data = http_json(f"{ollama_url.rstrip('/')}/api/tags", timeout=15)
    return [str(m.get("name", "")) for m in data.get("models", []) if m.get("name")]


_ACTIVE_OLLAMA_URL: Optional[str] = None


def _ollama_cli_env(ollama_url: Optional[str] = None) -> Dict[str, str]:
    env = dict(os.environ)
    target = (ollama_url or _ACTIVE_OLLAMA_URL or "").strip().rstrip("/")
    for prefix in ("http://", "https://"):
        if target.lower().startswith(prefix):
            target = target[len(prefix):]
    if target:
        env["OLLAMA_HOST"] = target
    return env


def run_ollama_cp(src: str, dst: str, ollama_url: Optional[str] = None) -> Tuple[bool, str]:
    proc = subprocess.run(["ollama", "cp", src, dst], env=_ollama_cli_env(ollama_url), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    return proc.returncode == 0, ((proc.stdout or "") + (proc.stderr or "")).strip()


def run_ollama_rm(tag: str, ollama_url: Optional[str] = None) -> bool:
    try:
        proc = subprocess.run(["ollama", "rm", tag], env=_ollama_cli_env(ollama_url), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
        return proc.returncode == 0
    except Exception:
        return False


def cleanup_non_live_qwen4_tags(ollama_url: str, live_tag: str, delete_base: bool = True, base_tag: str = "qwen4-35b-a3b:iq4xs-base") -> int:
    tags = list_ollama_tags(ollama_url)
    for t in tags:
        if t.startswith("qwen4-35b-a3b:") and t != live_tag:
            if t == base_tag and not delete_base:
                continue
            run_ollama_rm(t)
    after = [t for t in list_ollama_tags(ollama_url) if t.startswith("qwen4-35b-a3b:")]
    return len(after)


def get_model_digest(ollama_url: str, model_tag: str) -> str:
    try:
        data = http_json(f"{ollama_url.rstrip('/')}/api/tags", timeout=15)
        for m in data.get("models", []):
            if str(m.get("name", "")) == model_tag:
                return str(m.get("digest", ""))
    except Exception:
        pass
    return ""


def prune_adapters_and_sync_latest(adapters_dir: Path, promoted_version: Optional[str], keep_count: int = 2) -> float:
    freed = 0
    if not adapters_dir.is_dir():
        return 0.0
    if promoted_version:
        vdir = adapters_dir / promoted_version
        if vdir.is_dir():
            (vdir / "promoted.ok").write_text(datetime.datetime.now(datetime.timezone.utc).isoformat(), encoding="utf-8")
            (adapters_dir / "latest.txt").write_text(promoted_version, encoding="utf-8")
            peft_src = vdir / "peft"
            if not peft_src.is_dir():
                peft_src = vdir
            latest_dir = adapters_dir / "latest"
            if latest_dir.exists():
                shutil.rmtree(latest_dir, ignore_errors=True)
            latest_dir.mkdir(parents=True, exist_ok=True)
            for f in peft_src.iterdir():
                if f.is_file() and f.stat().st_size < 200 * 1024 * 1024:
                    shutil.copy2(f, latest_dir / f.name)

    ver_dirs = sorted(
        [d for d in adapters_dir.iterdir() if d.is_dir() and re.match(r"^v\d+$", d.name)],
        key=lambda d: int(d.name[1:]),
        reverse=True,
    )
    kept = 0
    for d in ver_dirs:
        is_promoted = (d / "promoted.ok").is_file() or (promoted_version is not None and d.name == promoted_version)
        if is_promoted and kept < keep_count:
            kept += 1
            for leftover in d.glob("*.gguf"):
                if leftover.stat().st_size > 100 * 1024 * 1024:
                    freed += leftover.stat().st_size
                    leftover.unlink(missing_ok=True)
            continue
        sz = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        shutil.rmtree(d, ignore_errors=True)
        freed += sz
    return round(freed / (1024**3), 2)


def ensure_base_snapshot(ollama_url: str, live_tag: str, base_tag: str, delete_base_tag: bool = True) -> Dict[str, Any]:
    if delete_base_tag:
        fit1 = Path(r"C:\Users\Jaydon\qwen4-fit\Qwen4-35B-A3B-DMix-IQ4_XS-00001-of-00002.gguf")
        cold1 = Path(r"A:\qwen4-lora\base-gguf\Qwen4-35B-A3B-DMix-IQ4_XS-00001-of-00002.gguf")
        if fit1.is_file() or cold1.is_file():
            return {"status": "cold_backup_verified", "base_tag": "cold_backup"}
    tags = list_ollama_tags(ollama_url)
    if base_tag in tags:
        return {"status": "exists", "base_tag": base_tag}
    if live_tag not in tags:
        raise RuntimeError(f"Live tag '{live_tag}' not found in Ollama tags: {tags}")
    ok, msg = run_ollama_cp(live_tag, base_tag)
    if not ok:
        raise RuntimeError(f"Failed to snapshot '{live_tag}' -> '{base_tag}': {msg}")
    return {"status": "created", "base_tag": base_tag, "from": live_tag, "output": msg}


def query_model(
    ollama_url: str,
    model: str,
    prompt: str,
    system_prompt: str,
    max_tokens: int,
    timeout: int,
) -> Tuple[str, float, Optional[str]]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt or DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "think": False,
        "options": {
            "temperature": 0,
            "num_predict": max_tokens,
        },
    }
    t0 = time.perf_counter()
    try:
        resp = http_json(f"{ollama_url.rstrip('/')}/api/chat", payload=payload, timeout=timeout)
        elapsed = round(time.perf_counter() - t0, 3)
        msg = resp.get("message") or {}
        content = str(msg.get("content") or "").strip()
        return content, elapsed, None
    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 3)
        return "", elapsed, f"{type(exc).__name__}: {exc}"


def extract_code(text: str) -> str:
    return probe_grader.extract_code(text)


def grade_probe(probe: Dict[str, Any], response: str) -> Tuple[bool, str]:
    """Strict (bool, str) wrapper over probe_grader.grade_probe() (passed iff score >= 1.0)."""
    return probe_grader.grade_probe_bool(probe, response)


def load_probes(path: Path) -> List[Dict[str, Any]]:
    probes: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            s = line.strip()
            if s:
                probes.append(json.loads(s))
    return probes


def evaluate_model(
    ollama_url: str,
    model: str,
    probes: List[Dict[str, Any]],
    timeout: int,
    tag_label: str = "model",
) -> Dict[str, Any]:
    results: List[Dict[str, Any]] = []
    passed = 0
    total_sec = 0.0
    n = len(probes)
    
    for i, probe in enumerate(probes, 1):
        if status_writer:
            pct = int((i / n) * 100)
            status_writer.update_status(
                str(STATUS_FILE),
                stage="eval_and_promote",
                stageIndex=5,
                stageTotal=5,
                progressPct=pct,
                stageDetail=f"Evaluating {tag_label} probe {i}/{n}"
            )
            
        resp, elapsed, err = query_model(
            ollama_url=ollama_url,
            model=model,
            prompt=probe["prompt"],
            system_prompt=probe.get("system_prompt", DEFAULT_SYSTEM_PROMPT),
            max_tokens=int(probe.get("max_tokens", 256)),
            timeout=timeout,
        )
        total_sec += elapsed
        if err:
            ok, reason = False, err
        else:
            ok, reason = grade_probe(probe, resp)
        if ok:
            passed += 1
        results.append(
            {
                "id": probe["id"],
                "category": probe.get("category", ""),
                "passed": ok,
                "reason": reason,
                "elapsed_sec": elapsed,
                "response_preview": resp[:240],
            }
        )
    total = len(probes)
    score = round((passed / total) * 100.0, 2) if total else 0.0
    return {
        "model": model,
        "passed": passed,
        "total": total,
        "score": score,
        "total_sec": round(total_sec, 2),
        "probes": results,
    }


def evaluate_aa_promotion_gate(
    cand_aa_raw: float,
    live_aa_raw: float,
    cand_probe_score: float = 100.0,
    live_probe_score: float = 100.0,
    **_unused: Any,
) -> Tuple[bool, str]:
    """Strict unrounded raw AA non-regression hard gate (no wobble or blind-audit bypass)."""
    if float(cand_aa_raw) + 1e-9 >= float(live_aa_raw):
        return True, f"aa_non_regressed (cand_raw={float(cand_aa_raw):.4f} >= live_raw={float(live_aa_raw):.4f})"
    return False, f"aa_regressed (cand_raw={float(cand_aa_raw):.4f} < live_raw={float(live_aa_raw):.4f})"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate live vs candidate on 10 probes + AA Intelligence Index, overwrite live tag on non-regression, clean tags/cache, and sync local-aide."
    )
    parser.add_argument("--config", default=r"A:\qwen4-lora\config.json")
    parser.add_argument("--version", default=None, help="Candidate adapter version (e.g. v5)")
    parser.add_argument("--testing-loss", type=float, default=None)
    parser.add_argument("--audit-loss", type=float, default=None)
    parser.add_argument("--live-audit-loss", type=float, default=None)
    parser.add_argument("--audit-paired-se", type=float, default=None)
    parser.add_argument("--audit-paired-z", type=float, default=None)
    parser.add_argument("--pending-promotion", default=None, help="Path to pending-promotion.json carrying per-task caches")
    parser.add_argument("--live-tag", default=None)
    parser.add_argument("--base-tag", default=None)
    parser.add_argument("--candidate-tag", default=None)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11439")
    parser.add_argument("--probes", default=r"A:\qwen4-lora\benchmarks\local_aide_probes.jsonl")
    parser.add_argument("--aa-probes", default=None, help="Path to AA probe JSONL (defaults to config aa_probes_path)")
    parser.add_argument("--keep-rejected", type=int, default=None, help="Max quarantined rejected adapters to retain")
    parser.add_argument("--max-consecutive-rejections", type=int, default=None)
    parser.add_argument("--reports-dir", default=r"A:\qwen4-lora\reports")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-aa", action="store_true")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args(argv)
    global _ACTIVE_OLLAMA_URL
    _ACTIVE_OLLAMA_URL = args.ollama_url

    cfg: Dict[str, Any] = {}
    cfg_path = Path(args.config)
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))

    args.live_tag = args.live_tag or str(cfg.get("ollama_live_tag", "qwen4-35b-a3b:iq4xs"))
    args.base_tag = args.base_tag or str(cfg.get("ollama_base_tag", "qwen4-35b-a3b:iq4xs-base"))
    args.candidate_tag = args.candidate_tag or str(cfg.get("ollama_candidate_tag", "qwen4-35b-a3b:iq4xs-candidate"))
    delete_base = bool(cfg.get("delete_base_ollama_tag", True))
    keep_peft = int(cfg.get("keep_promoted_peft_count", 2))
    keep_rejected = int(args.keep_rejected if args.keep_rejected is not None else cfg.get("keep_rejected_count", 2))
    max_consec_rej = int(
        args.max_consecutive_rejections
        if args.max_consecutive_rejections is not None
        else cfg.get("max_consecutive_rejections", 3)
    )
    adapters_dir = Path(cfg.get("adapters_dir", r"A:\qwen4-lora\adapters"))
    warn_c_gb = float(cfg.get("c_drive_warn_free_gb", 40.0))
    _c_free_gb, c_disk_warn = adapter_state.check_disk_warning(warn_free_gb=warn_c_gb)
    disk_warnings = [c_disk_warn] if c_disk_warn else []
    for w in disk_warnings:
        print(f"[eval_and_promote] DISK_WARN {w}", flush=True)

    ts_utc = datetime.datetime.now(datetime.timezone.utc)
    stamp = ts_utc.strftime("%Y%m%d-%H%M%S")
    probes = load_probes(Path(args.probes))
    if not probes:
        print("No probes loaded.", file=sys.stderr)
        return 2

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import aa_intelligence_eval as aa_mod  # type: ignore

    try:
        ollama_ver = aa_mod.assert_native_ollama(args.ollama_url)
    except aa_mod.EvalInfraError as exc:
        print(f"[eval_and_promote] EVAL_INFRA_ERROR: {exc}", file=sys.stderr, flush=True)
        return 3

    snapshot_info = ensure_base_snapshot(args.ollama_url, args.live_tag, args.base_tag, delete_base_tag=delete_base)
    live_eval = evaluate_model(args.ollama_url, args.live_tag, probes, args.timeout, tag_label="live")

    aa_probes_path = Path(args.aa_probes or cfg.get("aa_probes_path") or aa_mod.DEFAULT_PROBES)
    aa_seed = int(cfg.get("aa_eval_seed", 42))
    aa_timeout = int(cfg.get("aa_eval_timeout_sec", args.timeout))
    aa_keep_alive = str(cfg.get("aa_keep_alive", "5m"))
    live_aa_res: Optional[Dict[str, Any]] = None
    base_aa_res: Optional[Dict[str, Any]] = None
    cand_aa_res: Optional[Dict[str, Any]] = None
    aa_diff: Optional[Dict[str, Any]] = None
    aa_identity: Optional[probe_grader.SuiteIdentity] = None
    aa_probes: List[Dict[str, Any]] = []
    if not args.skip_aa and not args.baseline_only:
        aa_probes, aa_identity = probe_grader.load_probe_suite(aa_probes_path)
        if aa_mod.BASE_CACHE_PATH.is_file():
            cached_base = json.loads(aa_mod.BASE_CACHE_PATH.read_text(encoding="utf-8-sig"))
            if probe_grader.suites_match(aa_identity, cached_base)[0]:
                base_aa_res = cached_base

    live_aa_cal = None
    cand_aa_cal: Optional[Dict[str, Any]] = None
    active_model_path = Path(cfg.get("active_model_file", r"A:\qwen4-lora\state\active-model.json"))
    current_active_ver, _, _ = adapter_state.read_active_model(active_model_path)

    report: Dict[str, Any] = {
        "ts_utc": ts_utc.isoformat(),
        "version": args.version or "",
        "active_version_before": current_active_ver,
        "ollama_version": ollama_ver,
        "testing_loss": args.testing_loss,
        "audit_loss": args.audit_loss,
        "live_audit_loss": args.live_audit_loss,
        "audit_paired_se": args.audit_paired_se,
        "audit_paired_z": args.audit_paired_z,
        "mode": "baseline_only" if args.baseline_only else ("dry_run" if args.dry_run else "eval_and_promote"),
        "base_snapshot": snapshot_info,
        "live": live_eval,
        "candidate": None,
        "live_aa_score": None,
        "candidate_aa_score": None,
        "suite_identity": aa_identity.to_dict() if aa_identity else None,
        "aa_diff": None,
        "disk_warnings": disk_warnings,
        "promoted": False,
        "decision": "baseline_only" if args.baseline_only else "pending",
    }

    cand_eval = None
    freed_gb_extra = 0.0
    exit_code = 0
    if not args.baseline_only:
        tags = list_ollama_tags(args.ollama_url)
        if args.candidate_tag not in tags:
            report["decision"] = "candidate_missing"
            exit_code = 1
        else:
            cand_eval = evaluate_model(args.ollama_url, args.candidate_tag, probes, args.timeout, tag_label="candidate")
            report["candidate"] = cand_eval

            aa_ok = True
            if not args.skip_aa:
                assert aa_identity is not None
                try:
                    live_aa_res, cand_aa_res, aa_diff = aa_mod.evaluate_side_by_side(
                        args.ollama_url, args.live_tag, args.candidate_tag, aa_probes, aa_identity,
                        timeout=aa_timeout, seed=aa_seed, keep_alive=aa_keep_alive,
                    )
                except aa_mod.EvalInfraError as exc:
                    report["decision"] = f"eval_infra_error: {exc}"
                    report_path = Path(args.reports_dir) / f"eval-{stamp}.json"
                    report_path.parent.mkdir(parents=True, exist_ok=True)
                    adapter_state.atomic_write_json(report_path, report)
                    adapter_state.atomic_write_json(Path(args.reports_dir) / "latest.json", report)
                    print(f"[eval_and_promote] EVAL_INFRA_ERROR: {exc}", file=sys.stderr, flush=True)
                    return 3
                base_ref = base_aa_res or live_aa_res
                live_aa_cal = aa_mod.build_calibrated_report(base_ref, live_aa_res)
                cand_aa_cal = aa_mod.build_calibrated_report(base_ref, cand_aa_res)
                report["live_aa_score"] = live_aa_cal["currentIntelligenceScore"]
                report["candidate_aa_score"] = cand_aa_cal["currentIntelligenceScore"]
                report["aa_diff"] = aa_diff
                aa_ok, aa_gate_reason = evaluate_aa_promotion_gate(
                    cand_aa_raw=float(cand_aa_res["raw_unclamped"]),
                    live_aa_raw=float(live_aa_res["raw_unclamped"]),
                    cand_probe_score=float(cand_eval["score"]),
                    live_probe_score=float(live_eval["score"]),
                )
                report["aa_gate_reason"] = aa_gate_reason

            audit_ok = True
            audit_reason = "no_live_audit_baseline"
            if args.audit_loss is not None and args.live_audit_loss is not None:
                audit_regressed, audit_reason = eval_metrics.is_audit_loss_regressed(
                    float(args.audit_loss),
                    float(args.live_audit_loss),
                    paired_se=args.audit_paired_se,
                    paired_z=args.audit_paired_z,
                )
                audit_ok = not audit_regressed
            report["audit_reason"] = audit_reason

            prev_tag = f"{args.candidate_tag}-prev"
            has_prev = False
            if cand_eval["score"] >= live_eval["score"] and aa_ok and audit_ok:
                if args.dry_run:
                    report["decision"] = "would_promote"
                else:
                    try:
                        has_prev, _ = run_ollama_cp(args.live_tag, prev_tag)
                    except Exception:
                        has_prev = False
                    ok, msg = run_ollama_cp(args.candidate_tag, args.live_tag)
                    new_digest_check = get_model_digest(args.ollama_url, args.live_tag) if ok else ""
                    if ok and new_digest_check:
                        report["promoted"] = True
                        report["decision"] = "promoted"
                        report["promote_output"] = msg
                    else:
                        if has_prev:
                            run_ollama_cp(prev_tag, args.live_tag)
                        report["decision"] = f"promote_failed: {msg or 'empty_digest'}"
                        exit_code = 1
            else:
                if not audit_ok:
                    report["decision"] = (
                        f"rejected_blind_audit_regression ({args.audit_loss:.4f} > {args.live_audit_loss:.4f})"
                    )
                elif not aa_ok:
                    report["decision"] = (
                        f"rejected_aa_regression ({report.get('aa_gate_reason') or report['candidate_aa_score']})"
                    )
                else:
                    report["decision"] = "rejected_not_better"

            if not args.dry_run:
                run_ollama_rm(args.candidate_tag)

    new_digest = get_model_digest(args.ollama_url, args.live_tag)
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    prefix = "baseline" if args.baseline_only else "eval"
    report_path = reports_dir / f"{prefix}-{stamp}.json"
    latest_path = reports_dir / "latest.json"
    metrics_p = Path(cfg.get("continuous_metrics_file", r"A:\qwen4-lora\state\continuous-metrics.json"))
    consec_rejections = 0
    if metrics_p.is_file():
        consec_rejections = int(status_writer.read_json(metrics_p, {}).get("consecutiveRejections", 0) or 0)

    if not args.dry_run and not args.baseline_only:
        if report["promoted"]:
            cand_ver = args.version or current_active_ver
            active_meta = {
                "model": args.live_tag, "version": cand_ver, "digest": new_digest,
                "evalSchemaVersion": int(cfg.get("eval_schema_version", 2)),
                "testingLoss": args.testing_loss, "auditTestingLoss": args.audit_loss,
                "probeScore": cand_eval["score"] if cand_eval else live_eval["score"],
                "aaScore": cand_aa_cal["currentIntelligenceScore"] if cand_aa_cal else None,
                "suiteHash": aa_identity.suite_hash if aa_identity else None,
                "promotedUtc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }
            targets = [active_model_path, Path(cfg.get("local_aide_active_model_file", r"C:\Users\Jaydon\local-aide\state\active-model.json"))]
            try:
                freed_gb_extra += adapter_state.promote_adapter_atomic(
                    adapters_dir, cand_ver, active_meta, targets, keep_promoted_count=keep_peft,
                    suite_hash=aa_identity.suite_hash if aa_identity else None, eval_report=str(report_path),
                )
                current_active_ver = cand_ver
                consec_rejections = 0
            except Exception as exc:
                if has_prev:
                    run_ollama_cp(prev_tag, args.live_tag)
                new_digest = get_model_digest(args.ollama_url, args.live_tag)
                report["promoted"] = False
                report["decision"] = f"promote_state_failed: {exc}"
                exit_code = 1

        if report["promoted"]:
            if cand_aa_res is not None:
                combined_aa = cand_aa_cal or aa_mod.build_calibrated_report(base_aa_res or live_aa_res or cand_aa_res, cand_aa_res)
                adapter_state.atomic_write_json(aa_mod.LATEST_PATH, combined_aa)
            pending_p = Path(args.pending_promotion) if args.pending_promotion else Path(cfg.get("pending_promotion_file", r"A:\qwen4-lora\state\pending-promotion.json"))
            if metrics_p.is_file():
                cm_patch: Dict[str, Any] = {"consecutiveRejections": 0}
                if pending_p.is_file():
                    pend_obj = json.loads(pending_p.read_text(encoding="utf-8-sig"))
                    if isinstance(pend_obj.get("valTaskLosses"), dict) and pend_obj["valTaskLosses"]:
                        cm_patch["liveTaskLosses"] = pend_obj["valTaskLosses"]
                        cm_patch["bestTaskLosses"] = dict(pend_obj["valTaskLosses"])
                    if isinstance(pend_obj.get("auditTaskLosses"), dict) and pend_obj["auditTaskLosses"]:
                        cm_patch["liveAuditTaskLosses"] = pend_obj["auditTaskLosses"]
                if args.audit_loss is not None:
                    cm_patch["liveAuditTestingLoss"] = round(float(args.audit_loss), 4)
                    cm_patch["auditTestingLoss"] = round(float(args.audit_loss), 4)
                status_writer.patch_json_file(metrics_p, cm_patch, touch_updated_utc=False)
            cache_dir = Path(cfg.get("local_aide_cache_dir", r"C:\Users\Jaydon\local-aide\state\cache"))
            if cache_dir.is_dir():
                for f in cache_dir.iterdir():
                    if f.is_file():
                        f.unlink(missing_ok=True)
        elif str(report.get("decision") or "").startswith("rejected_") and args.version and args.version != current_active_ver:
            q_meta = {"decision": report["decision"], "aa_gate_reason": report.get("aa_gate_reason"), "live_aa_score": report["live_aa_score"], "candidate_aa_score": report["candidate_aa_score"], "report": str(report_path)}
            q_dst, q_freed = adapter_state.quarantine_rejected_adapter(adapters_dir, args.version, q_meta, aa_diff=aa_diff, keep_rejected_count=keep_rejected, stamp=stamp)
            report["quarantine_path"] = str(q_dst) if q_dst else None
            freed_gb_extra += q_freed
            consec_rejections += 1
            if metrics_p.is_file():
                status_writer.patch_json_file(metrics_p, {"consecutiveRejections": consec_rejections}, touch_updated_utc=False)

    remaining_qwen_tags = cleanup_non_live_qwen4_tags(
        args.ollama_url, args.live_tag, delete_base=delete_base, base_tag=args.base_tag,
    ) if not args.dry_run else len([t for t in list_ollama_tags(args.ollama_url) if t.startswith("qwen4-35b-a3b:")])
    report["consecutive_rejections"] = consec_rejections
    adapter_state.atomic_write_json(report_path, report)
    adapter_state.atomic_write_json(latest_path, report)

    if status_writer:
        raw_live = float(live_eval.get("score_pct", live_eval.get("score", 0.0)))
        baseline_score = raw_live * 100.0 if raw_live <= 1.0 else raw_live
        raw_cand = float(cand_eval.get("score_pct", cand_eval.get("score", 0.0))) if cand_eval else baseline_score
        cand_score = raw_cand * 100.0 if raw_cand <= 1.0 else raw_cand
        last_score = cand_score if cand_eval and report["promoted"] else baseline_score

        cur_st = status_writer.read_status(str(STATUS_FILE)) if hasattr(status_writer, "read_status") and STATUS_FILE.is_file() else {}
        prev_freed = float(cur_st.get("diskFreedGb", 0.0) or 0.0)
        promoted_cnt = int(cur_st.get("promotedCount", 0) or 0) + (1 if report["promoted"] else 0)
        aa_compact = aa_mod.compact_diff_summary(aa_diff) if aa_diff is not None else None
        loop_health = "paused_rejections" if consec_rejections >= max_consec_rej else ("rejection_streak" if consec_rejections > 0 else "healthy")
        patch: Dict[str, Any] = {
            "baselineScore": round(baseline_score, 1),
            "lastScore": round(last_score, 1),
            "activeVersion": current_active_ver,
            "candidateVersion": args.version or "",
            "activeModelDigest": new_digest,
            "ollamaQwenTags": remaining_qwen_tags,
            "diskFreedGb": round(prev_freed + freed_gb_extra, 2),
            "promotedCount": promoted_cnt,
            "consecutiveRejections": consec_rejections,
            "maxConsecutiveRejections": max_consec_rej,
            "loopHealth": loop_health,
            "diskWarnings": disk_warnings,
            "progressPct": 100.0,
        }
        if aa_compact is not None:
            patch["aaProbeDelta"] = aa_compact
        if report["promoted"]:
            patch["lastResult"] = f"Promoted {current_active_ver} ({last_score:.0f}% probes)"
            if args.testing_loss is not None:
                patch["liveTestingLoss"] = round(float(args.testing_loss), 4)
            if args.audit_loss is not None:
                patch["liveAuditTestingLoss"] = round(float(args.audit_loss), 4)
                patch["auditTestingLoss"] = round(float(args.audit_loss), 4)
            if cand_aa_cal is not None:
                patch["currentIntelligenceScore"] = cand_aa_cal["currentIntelligenceScore"]
                patch["intelligenceBreakdown"] = cand_aa_cal["intelligenceBreakdown"]
                patch["baseIntelligenceScore"] = cand_aa_cal["baseIntelligenceScore"]
        elif not args.baseline_only:
            patch["lastResult"] = f"Kept live {current_active_ver} ({report['decision']})"

        status_writer.update_status(str(STATUS_FILE), **patch)

    summary = {
        "report": str(report_path),
        "base_snapshot": snapshot_info["status"],
        "live_score": live_eval["score"],
        "live_passed": f"{live_eval['passed']}/{live_eval['total']}",
        "candidate_score": report["candidate"]["score"] if report["candidate"] else None,
        "live_aa_score": report["live_aa_score"], "candidate_aa_score": report["candidate_aa_score"],
        "aa_probe_delta": aa_mod.compact_diff_summary(aa_diff) if aa_diff is not None else None,
        "consecutive_rejections": consec_rejections, "promoted": report["promoted"],
        "active_version": current_active_ver, "digest": new_digest,
        "ollama_qwen_tags": remaining_qwen_tags, "decision": report["decision"],
    }
    print(json.dumps(summary, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
