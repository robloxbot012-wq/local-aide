#!/usr/bin/env python3
"""
Persistent In-VRAM Continuous rsLoRA Trainer for Qwen4-35B-A3B.

Features:
- Loads NVMe-hardlinked Qwen4-35B-A3B-DMix-IQ4_XS ONCE into VRAM (~5.5 min), then trains
  indefinitely across streaming rounds at ~90% GPU efficiency until Stop Training.
- Targets Attention + all 40 Q8_0 shared_expert MLP layers with rsLoRA (r=32, alpha=32)
  and validates 100% key parity with export_adapter.HF_TO_GGUF_MAP.
- Uses sequence packing (max_seq_len=2048) & batch_size=2 (with auto OOM fallback to 1).
- Evaluates exact frozen Testing Loss (A:\\qwen4-lora\\datasets\\test.jsonl) after each round
  (~10s in VRAM), rolls back + halves LR after 2 consecutive worse rounds, and deletes all
  temporary round datasets & checkpoints immediately after each turn.
- Exits cleanly with code 42 (promote & continue) or 43 (promote & stop) to release 100%
  Windows CUDA VRAM before Ollama GGUF merge/eval/promotion.
"""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace as dc_replace
import gc
import inspect
import json
import math
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "max_split_size_mb:128,garbage_collection_threshold:0.8" if os.name == "nt" else "expandable_segments:True",
)
os.environ.setdefault("UNSLOTH_GC_PINNED_MAX_GB", "4")

import unsloth  # noqa: F401 - must import before transformers/peft/trl for Blackwell patches

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import adapter_state
import dataset_stream
import eval_metrics
import export_adapter
import fit_control
from status_writer import read_status, update_status
from train_lora import (
    EXIT_OOM_STEPDOWN,
    _is_finite,
    build_text_dataset,
    cleanup_cuda_memory,
    configure_hf_env,
    estimate_avg_tokens,
    is_cuda_oom_error,
    load_config,
    load_jsonl_rows,
    load_model_unsloth_gguf,
)

EXIT_CLEAN_STOP = 0
EXIT_PROMOTE_AND_CONTINUE = 42
EXIT_PROMOTE_AND_STOP = 43
TARGET_REGEX = r".*\.(self_attn\.(q|k|v|o)_proj|linear_attn\.out_proj|mlp\.shared_expert\.(gate|up|down)_proj)$"


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [continuous_trainer] {msg}", flush=True)


def _atomic_write_json(path: Path, data: Any) -> None:
    adapter_state.atomic_write_json(path, data)


def is_continuous_armed(cfg: Dict[str, Any]) -> bool:
    p = Path(cfg.get("continuous_state_file", r"A:\qwen4-lora\state\continuous-mode.json"))
    if not p.is_file():
        return True
    try:
        obj = json.loads(p.read_text(encoding="utf-8-sig"))
        return bool(obj.get("continuousEnabled", True))
    except Exception:
        return True


def is_stop_requested(cfg: Dict[str, Any]) -> bool:
    flag = Path(cfg.get("stop_flag_file", r"A:\qwen4-lora\state\stop-requested.flag"))
    if flag.is_file():
        return True
    return not is_continuous_armed(cfg)


def next_candidate_version(
    adapters_dir: Path,
    metrics: Optional[Dict[str, Any]] = None,
    active_version: str = "base",
) -> str:
    return adapter_state.next_candidate_version(adapters_dir, metrics=metrics, active_version=active_version)


def resolve_compatible_promoted_peft(
    adapters_dir: Path,
    lora_r: int,
    lora_alpha: int,
    use_rslora: bool,
    active_model_path: Optional[Path] = None,
) -> Tuple[Optional[Path], str]:
    am_path = active_model_path or (adapters_dir.parent / "state" / "active-model.json")
    return adapter_state.resolve_promoted_adapter(
        adapters_dir, am_path, lora_r, lora_alpha, use_rslora, log_fn=log
    )


def validate_peft_keys_and_coverage(model: Any) -> Tuple[int, int]:
    total_lora = 0
    shexp_lora = 0
    unmapped: List[str] = []
    for name, param in model.named_parameters():
        if "lora_" not in name or not param.requires_grad:
            continue
        total_lora += 1
        parsed = export_adapter.parse_peft_layer_key(name)
        if parsed is None:
            unmapped.append(name)
            continue
        _, mod_path, _ = parsed
        gg = export_adapter.HF_TO_GGUF_MAP.get(mod_path)
        if not gg:
            unmapped.append(name)
            continue
        if "shexp" in gg:
            shexp_lora += 1
    if unmapped:
        raise RuntimeError(f"Unmapped PEFT LoRA keys detected ({len(unmapped)}): {unmapped[:6]}")
    if total_lora == 0 or shexp_lora == 0:
        raise RuntimeError(f"Expected Attention + shared_expert LoRA params, got total={total_lora}, shexp={shexp_lora}")
    return total_lora, shexp_lora


def prepare_frozen_test_tensors(
    test_rows: List[Dict[str, Any]],
    tokenizer: Any,
    max_seq_len: int,
) -> List[Tuple[str, str, Any, Any]]:
    """
    Tokenize evaluation rows with exact assistant-only masking.
    Prefers Qwen4's native `return_assistant_tokens_mask=True`, falling back only to
    prefix-verified prompt masking (never the unsafe `len // 2` heuristic).
    Returns list of (task_id, category, input_tensor, labels_tensor).
    """
    import torch

    prepared: List[Tuple[str, str, Any, Any]] = []
    has_template = bool(getattr(tokenizer, "chat_template", None))
    native_mask_ok = 0
    prefix_fallback_ok = 0
    skipped = 0

    for idx, row in enumerate(test_rows):
        msgs = row.get("messages") or []
        if len(msgs) < 2:
            skipped += 1
            continue

        task_id = str(row.get("prompt_hash") or f"task_{idx}")
        category = str(row.get("category") or "general").strip().lower()
        full_ids: Optional[List[int]] = None
        labels_list: Optional[List[int]] = None

        # 1. Preferred: exact chat_template assistant token mask
        if has_template:
            try:
                encoded = tokenizer.apply_chat_template(
                    msgs,
                    tokenize=True,
                    add_generation_prompt=False,
                    return_assistant_tokens_mask=True,
                    return_dict=True,
                )
                ids = encoded.get("input_ids") if isinstance(encoded, dict) else getattr(encoded, "input_ids", None)
                asst_mask = encoded.get("assistant_masks") if isinstance(encoded, dict) else getattr(encoded, "assistant_masks", None)
                if isinstance(ids, list) and ids and isinstance(ids[0], list):
                    ids = ids[0]
                if isinstance(asst_mask, list) and asst_mask and isinstance(asst_mask[0], list):
                    asst_mask = asst_mask[0]
                if isinstance(ids, list) and isinstance(asst_mask, list) and len(ids) == len(asst_mask):
                    ids = [int(t) for t in ids[:max_seq_len]]
                    mask_slice = [int(m) for m in asst_mask[:max_seq_len]]
                    if len(ids) >= 6 and sum(1 for m in mask_slice if m == 1) >= 4:
                        full_ids = ids
                        labels_list = [tok if m == 1 else -100 for tok, m in zip(ids, mask_slice)]
                        native_mask_ok += 1
            except Exception:
                pass

        # 2. Prefix-verified fallback (no len // 2 corruption)
        if full_ids is None or labels_list is None:
            if has_template:
                try:
                    full_txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
                    prompt_txt = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
                except Exception:
                    full_txt = "\n".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in msgs) + "\n"
                    prompt_txt = "\n".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in msgs[:-1]) + "\n<|im_start|>assistant\n"
            else:
                full_txt = "\n".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in msgs) + "\n"
                prompt_txt = "\n".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in msgs[:-1]) + "\n<|im_start|>assistant\n"

            f_ids = tokenizer(full_txt, truncation=True, max_length=max_seq_len, add_special_tokens=False)["input_ids"]
            p_ids = tokenizer(prompt_txt, truncation=True, max_length=max_seq_len, add_special_tokens=False)["input_ids"]
            if len(f_ids) < 6 or len(p_ids) >= len(f_ids) - 3:
                skipped += 1
                continue
            # Verify prompt prefix aligns with full sequence before masking
            p_len = 0
            while p_len < len(p_ids) and p_len < len(f_ids) and f_ids[p_len] == p_ids[p_len]:
                p_len += 1
            if p_len < max(1, len(p_ids) - 2) or (len(f_ids) - p_len) < 4:
                skipped += 1
                continue
            full_ids = [int(t) for t in f_ids]
            labels_list = [-100] * p_len + full_ids[p_len:]
            prefix_fallback_ok += 1

        input_tensor = torch.tensor([full_ids], dtype=torch.long)
        labels_tensor = torch.tensor([labels_list], dtype=torch.long)
        prepared.append((task_id, category, input_tensor, labels_tensor))

    if skipped > 0 or prefix_fallback_ok > 0:
        log(
            f"Prepared {len(prepared)}/{len(test_rows)} eval tensors "
            f"(native_mask={native_mask_ok}, prefix_fallback={prefix_fallback_ok}, skipped={skipped}, max_seq_len={max_seq_len})"
        )
    return prepared


def evaluate_testing_loss(
    model: Any,
    test_tensors: List[Tuple[str, str, Any, Any]],
    pad_token_id: int = 0,
    eval_batch_size: int = 1,
    category_weights: Optional[Dict[str, float]] = None,
    ref_task_losses: Optional[Dict[str, float]] = None,
) -> Tuple[eval_metrics.EvalSummary, float]:
    import torch

    t0 = time.time()
    was_training = bool(model.training)
    device = next((p.device for p in model.parameters() if p.device.type == "cuda"), torch.device("cuda:0"))
    model.eval()
    loss_fct = torch.nn.CrossEntropyLoss(reduction="none", ignore_index=-100)
    sorted_tensors = sorted(test_tensors, key=lambda item: int(item[2].size(1)))
    cur_bs = max(1, int(eval_batch_size))

    def _run_batched(bs: int) -> List[eval_metrics.TaskEvalResult]:
        task_results: List[eval_metrics.TaskEvalResult] = []
        with torch.inference_mode():
            for i in range(0, len(sorted_tensors), bs):
                chunk = sorted_tensors[i : i + bs]
                if len(chunk) == 1:
                    inp = chunk[0][2].to(device, non_blocking=True)
                    lbl = chunk[0][3].to(device, non_blocking=True)
                    attn = torch.ones_like(inp)
                else:
                    max_len = max(int(x[2].size(1)) for x in chunk)
                    b = len(chunk)
                    inp = torch.full((b, max_len), int(pad_token_id), dtype=torch.long)
                    lbl = torch.full((b, max_len), -100, dtype=torch.long)
                    attn = torch.zeros((b, max_len), dtype=torch.long)
                    for row_i, (_, _, t_in, t_lb) in enumerate(chunk):
                        L = int(t_in.size(1))
                        inp[row_i, :L] = t_in[0]
                        lbl[row_i, :L] = t_lb[0]
                        attn[row_i, :L] = 1
                    inp = inp.to(device, non_blocking=True)
                    lbl = lbl.to(device, non_blocking=True)
                    attn = attn.to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(input_ids=inp, attention_mask=attn, use_cache=False)
                    logits = out.logits
                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_labels = lbl[:, 1:].contiguous()
                    tok_losses = loss_fct(
                        shift_logits.view(-1, shift_logits.size(-1)).float(),
                        shift_labels.view(-1),
                    ).view(shift_labels.shape)
                    valid_mask = shift_labels != -100
                    row_nlls = (tok_losses * valid_mask).sum(dim=1).detach().cpu().tolist()
                    row_toks = valid_mask.sum(dim=1).detach().cpu().tolist()

                for (tid, cat, _, _), nll_val, tok_cnt in zip(chunk, row_nlls, row_toks):
                    tc = int(tok_cnt)
                    nv = float(nll_val)
                    if tc > 0 and math.isfinite(nv):
                        task_results.append(
                            eval_metrics.TaskEvalResult(
                                task_id=tid,
                                category=cat,
                                nll_sum=nv,
                                token_count=tc,
                            )
                        )
        return task_results

    task_results: List[eval_metrics.TaskEvalResult] = []
    try:
        while True:
            try:
                task_results = _run_batched(cur_bs)
                break
            except Exception as exc:
                if is_cuda_oom_error(exc) and cur_bs > 1:
                    next_bs = max(1, cur_bs // 2)
                    log(f"Testing Loss eval OOM ({type(exc).__name__}) at eval_batch_size={cur_bs}; retrying with eval_batch_size={next_bs}")
                    cur_bs = next_bs
                    if not cleanup_cuda_memory():
                        raise
                else:
                    raise
    finally:
        if was_training:
            try:
                model.train()
            except Exception:
                pass
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    summary = eval_metrics.summarize_eval(
        task_results,
        category_weights=category_weights,
        ref_task_losses=ref_task_losses,
    )
    return summary, round(time.time() - t0, 1)


def _load_metrics_state(
    metrics_path: Path,
    active_model_path: Path,
    expected_schema_version: int = 2,
) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "round": 0,
        "globalStep": 0,
        "evalSchemaVersion": 1,
        "baseTestingLoss": None,
        "liveTestingLoss": None,
        "bestTestingLoss": None,
        "microTestingLoss": None,
        "freshTestingLoss": None,
        "testingLossCi95": None,
        "testingLossPairedSe": None,
        "testingLossPairedZ": None,
        "testingLossCategories": {},
        "anchorFreshDrift": None,
        "anchorFreshDriftEma": None,
        "liveTaskLosses": {},
        "bestTaskLosses": {},
        "liveAuditTestingLoss": None,
        "auditTestingLoss": None,
        "auditPairedSe": None,
        "auditPairedZ": None,
        "liveAuditTaskLosses": {},
        "improvedSincePromote": 0,
        "worseStreak": 0,
        "currentLr": None,
        "effectiveBatchSize": None,
        "lossHistory": [],
        "lossStepIndices": [],
        "lossHistoryStartStep": 0,
        "testingLossHistory": [],
        "testingLossStepIndices": [],
        "promotedCount": 0,
        "highestVersionNum": 0,
        "consecutiveRejections": 0,
        "diskFreedGb": 0.0,
        "startLoss": None,
        "bestTrainLoss": None,
    }
    if metrics_path.is_file():
        try:
            loaded = json.loads(metrics_path.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                state.update(loaded)
        except Exception:
            pass
    if active_model_path.is_file():
        try:
            am = json.loads(active_model_path.read_text(encoding="utf-8-sig"))
            am_schema = int(am.get("evalSchemaVersion", 1) or 1)
            if (
                am_schema == int(expected_schema_version)
                and am.get("testingLoss") is not None
                and state.get("liveTestingLoss") is None
            ):
                state["liveTestingLoss"] = float(am["testingLoss"])
        except Exception:
            pass
    return state


def _get_live_status_extras(cfg: Dict[str, Any]) -> Tuple[int, str, float]:
    status_path = Path(cfg.get("status_file", r"A:\qwen4-lora\state\training-status.json"))
    st = read_status(str(status_path))
    am_path = Path(cfg.get("active_model_file", r"A:\qwen4-lora\state\active-model.json"))
    digest = str(st.get("activeModelDigest") or "")
    if am_path.is_file():
        try:
            am = json.loads(am_path.read_text(encoding="utf-8-sig"))
            if am.get("digest"):
                digest = str(am["digest"])
        except Exception:
            pass
    qtags = int(st.get("ollamaQwenTags", 1) or 1)
    freed = float(st.get("diskFreedGb", 0.0) or 0.0)
    return qtags, digest, freed


def run_continuous(args: argparse.Namespace) -> int:
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel

    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    hf_home = configure_hf_env(cfg)

    status_path = Path(cfg.get("status_file", r"A:\qwen4-lora\state\training-status.json"))
    adapters_dir = Path(cfg.get("adapters_dir", r"A:\qwen4-lora\adapters"))
    metrics_path = Path(cfg.get("continuous_metrics_file", r"A:\qwen4-lora\state\continuous-metrics.json"))
    pending_path = Path(cfg.get("pending_promotion_file", r"A:\qwen4-lora\state\pending-promotion.json"))
    active_model_path = Path(cfg.get("active_model_file", r"A:\qwen4-lora\state\active-model.json"))
    adapters_dir.mkdir(parents=True, exist_ok=True)

    run_start_ts = time.time()
    eval_schema_version = int(cfg.get("eval_schema_version", 2))
    prev_status = read_status(str(status_path))
    metrics = _load_metrics_state(metrics_path, active_model_path, expected_schema_version=eval_schema_version)
    qwen_tags, active_digest, prev_freed_gb = _get_live_status_extras(cfg)
    if metrics.get("diskFreedGb", 0.0) < prev_freed_gb:
        metrics["diskFreedGb"] = prev_freed_gb

    eval_max_seq_len = int(cfg.get("eval_max_seq_len", 1024))
    fresh_eval_size = int(cfg.get("fresh_eval_size", 32))
    eval_cat_weights = cfg.get("eval_category_weights") or eval_metrics.DEFAULT_CATEGORY_WEIGHTS
    max_consec_rej = int(cfg.get("max_consecutive_rejections", 3))
    _c_free_gb, c_disk_warn = adapter_state.check_disk_warning(warn_free_gb=float(cfg.get("c_drive_warn_free_gb", 40.0)))
    disk_warnings = [c_disk_warn] if c_disk_warn else []
    for dw in disk_warnings:
        log(f"DISK_WARN {dw}")

    # One-time clean baseline migration when upgrading to eval_schema_version >= 2
    if int(metrics.get("evalSchemaVersion") or 1) < eval_schema_version:
        old_v = int(metrics.get("evalSchemaVersion") or 1)
        log(
            f"Migrating metrics evalSchemaVersion {old_v} -> {eval_schema_version}: "
            f"resetting Testing Loss baselines, task caches, and FitController window so v1/v2 scales never mix."
        )
        metrics["evalSchemaVersion"] = eval_schema_version
        metrics["baseTestingLoss"] = None
        metrics["liveTestingLoss"] = None
        metrics["bestTestingLoss"] = None
        metrics["microTestingLoss"] = None
        metrics["freshTestingLoss"] = None
        metrics["testingLossCi95"] = None
        metrics["testingLossPairedSe"] = None
        metrics["testingLossPairedZ"] = None
        metrics["testingLossCategories"] = {}
        metrics["anchorFreshDrift"] = None
        metrics["anchorFreshDriftEma"] = None
        metrics["liveTaskLosses"] = {}
        metrics["bestTaskLosses"] = {}
        metrics["liveAuditTestingLoss"] = None
        metrics["auditTestingLoss"] = None
        metrics["auditPairedSe"] = None
        metrics["auditPairedZ"] = None
        metrics["liveAuditTaskLosses"] = {}
        metrics["testingLossHistory"] = []
        metrics["testingLossStepIndices"] = []
        metrics["improvedSincePromote"] = 0
        metrics["worseStreak"] = 0
        metrics.pop("fit", None)
        _atomic_write_json(metrics_path, metrics)

    lora_r = int(cfg.get("lora_r", 32))
    lora_alpha = int(cfg.get("lora_alpha", 32))
    use_rslora = bool(cfg.get("use_rslora", True))
    lora_dropout = float(cfg.get("lora_dropout", 0.05))
    fit_cfg = fit_control.FitConfig.from_dict(cfg)
    fit_env = fit_control.load_fit_envelope(metrics, cfg, fit_cfg)
    fit_hp = fit_control.hyperparams_from_state(fit_env["controller"], fit_cfg)
    weight_decay = float(fit_hp["wd"])
    max_seq_len = int(cfg.get("max_seq_len", 2048))
    packing = bool(cfg.get("packing", True))
    base_lr = float(fit_hp["lr"])
    min_lr = float(cfg.get("min_learning_rate", 5e-6))
    lr_decay = float(cfg.get("lr_decay_factor", 0.5))
    max_grad_norm = float(cfg.get("max_grad_norm", 1.0))
    batch_size = int(metrics.get("effectiveBatchSize") or cfg.get("batch_size", 2))
    grad_accum = int(cfg.get("gradient_accumulation_steps", 4))
    round_steps = int(fit_hp["round_steps"])
    gold_reuse_fraction = float(fit_hp["reuse"])
    promo_delta = float(cfg.get("promotion_testing_loss_delta", 0.06))
    promo_max_rounds = int(cfg.get("promotion_max_improved_rounds", 5))
    min_rounds_before_promote = int(cfg.get("min_rounds_before_promote", 2))
    max_worse_streak = int(cfg.get("max_worse_rounds_before_rollback", 2))
    log(
        f"Fit controller ready (mode={fit_cfg.mode}, phase={fit_env['controller'].phase}): "
        f"lr={base_lr:.2e}, wd={weight_decay}, steps={round_steps}, reuse={gold_reuse_fraction:.2f}"
    )

    # 1. Clean any leftover temp round files / _checkpoints before loading
    freed_init = dataset_stream.cleanup_round_data(None, cfg)
    if freed_init > 0:
        metrics["diskFreedGb"] = round(float(metrics["diskFreedGb"]) + (freed_init / (1024**3)), 3)

    # 2. Clear stale pending promotion file (v2 eval sets are built/verified with tokenizer right after load)
    pending_path.unlink(missing_ok=True)

    lora_summary = f"rsLoRA r={lora_r} a={lora_alpha} Attn+SharedMLP pack={max_seq_len}"
    update_status(
        status_path,
        state="running",
        stage="train_lora",
        stageIndex=2,
        stageTotal=5,
        stageDetail="Loading Qwen4 Direct-GGUF into Blackwell VRAM (persistent session)...",
        continuousEnabled=is_continuous_armed(cfg),
        stopRequested=is_stop_requested(cfg),
        round=int(metrics["round"]),
        promotedCount=int(metrics["promotedCount"]),
        improvedSincePromote=int(metrics["improvedSincePromote"]),
        testRows=int(cfg.get("test_size", 64)),
        evalSchemaVersion=eval_schema_version,
        loraConfigSummary=lora_summary,
        testingLoss=metrics.get("liveTestingLoss"),
        baseTestingLoss=metrics.get("baseTestingLoss"),
        bestTestingLoss=metrics.get("bestTestingLoss"),
        liveTestingLoss=metrics.get("liveTestingLoss"),
        microTestingLoss=metrics.get("microTestingLoss"),
        freshTestingLoss=metrics.get("freshTestingLoss"),
        testingLossCi95=metrics.get("testingLossCi95"),
        testingLossPairedSe=metrics.get("testingLossPairedSe"),
        testingLossPairedZ=metrics.get("testingLossPairedZ"),
        testingLossCategories=metrics.get("testingLossCategories") or {},
        auditTestingLoss=metrics.get("auditTestingLoss"),
        liveAuditTestingLoss=metrics.get("liveAuditTestingLoss"),
        auditPairedSe=metrics.get("auditPairedSe"),
        auditPairedZ=metrics.get("auditPairedZ"),
        anchorFreshDrift=metrics.get("anchorFreshDrift"),
        anchorFreshDriftEma=metrics.get("anchorFreshDriftEma"),
        testingLossHistory=list(metrics.get("testingLossHistory", [])),
        testingLossStepIndices=list(metrics.get("testingLossStepIndices", [])),
        lossHistory=list(metrics.get("lossHistory", [])),
        lossStepIndices=list(metrics.get("lossStepIndices", [])),
        lossHistoryStartStep=int(metrics.get("lossHistoryStartStep", 0) or 0),
        evalLossHistory=list(metrics.get("testingLossHistory", [])),
        activeVersion=adapter_state.read_active_model(active_model_path)[0],
        consecutiveRejections=int(metrics.get("consecutiveRejections", 0) or 0),
        maxConsecutiveRejections=max_consec_rej,
        loopHealth=("paused_rejections" if int(metrics.get("consecutiveRejections", 0) or 0) >= max_consec_rej else ("rejection_streak" if int(metrics.get("consecutiveRejections", 0) or 0) > 0 else "healthy")),
        globalStep=int(metrics.get("globalStep", 0) or 0),
        completedRounds=int(metrics.get("round", 0) or 0),
        diskWarnings=disk_warnings,
        ollamaQwenTags=qwen_tags,
        activeModelDigest=active_digest,
        diskFreedGb=round(float(metrics["diskFreedGb"]), 2),
        holdoutRows=int(cfg.get("test_size", 64)),
    )

    if is_stop_requested(cfg):
        log("Stop requested before model load; exiting cleanly.")
        return EXIT_CLEAN_STOP

    # Enable Blackwell TF32 matmul fast paths
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass

    # 4. Load Qwen4-35B-A3B ONCE into VRAM via GPU-Saturation Ladder (zero disk offload!)
    profiles = cfg.get("gpu_saturation_profiles") or [
        {
            "name": "configured",
            "offload_layers": cfg.get("offload_layers", 0),
            "offload_embedding": cfg.get("offload_embedding", True),
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "max_seq_len": max_seq_len,
        }
    ]
    start_profile_idx = max(0, min(int(getattr(args, "profile_index", 0) or 0), len(profiles) - 1))
    model = None
    tokenizer = None
    base_label = ""
    active_profile_idx = start_profile_idx
    active_profile: Dict[str, Any] = profiles[start_profile_idx]
    last_load_exc: Optional[Exception] = None
    for idx_p in range(start_profile_idx, len(profiles)):
        prof = profiles[idx_p]
        p_name = str(prof.get("name", f"profile-{idx_p}"))
        p_offload = prof.get("offload_layers", 0)
        p_offload_emb = prof.get("offload_embedding", None)
        log(f"Trying GPU saturation profile [{idx_p+1}/{len(profiles)}]: {p_name} (offload_layers={p_offload}, offload_embedding={p_offload_emb})")
        try:
            model, tokenizer, base_label = load_model_unsloth_gguf(
                cfg=cfg,
                hf_home=hf_home,
                status_path=status_path,
                run_start_ts=run_start_ts,
                offload_layers_override=p_offload,
                offload_embedding_override=p_offload_emb,
                disable_hf_fallback=True,
            )
            active_profile_idx = idx_p
            active_profile = prof
            batch_size = int(prof.get("batch_size", batch_size))
            grad_accum = int(prof.get("grad_accum", grad_accum))
            max_seq_len = int(prof.get("max_seq_len", max_seq_len))
            log(f"Activated GPU saturation profile '{p_name}': gpu_layers={40 - int(p_offload) if isinstance(p_offload, int) else 'auto'}/40, bs={batch_size}x{grad_accum}, pack={max_seq_len}")
            break
        except Exception as exc:
            last_load_exc = exc
            log(f"Profile '{p_name}' failed ({type(exc).__name__}: {exc}); stepping down VRAM ladder...")
            try:
                if model is not None:
                    del model
            except Exception:
                pass
            model = None
            cuda_ok = cleanup_cuda_memory()
            if not cuda_ok and idx_p + 1 < len(profiles):
                return EXIT_OOM_STEPDOWN

    if model is None or tokenizer is None:
        raise RuntimeError(f"All GPU saturation profiles failed to load Qwen4 GGUF (last error: {last_load_exc})")

    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    eval_pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0))
    eval_batch_size = int(cfg.get("eval_batch_size", 1))
    prefetch_enabled = bool(cfg.get("prefetch_next_round", True))
    active_offload = active_profile.get("offload_layers", 0)
    gpu_layers_tag = f"{40 - int(active_offload)}/40L" if isinstance(active_offload, int) else "autoL"

    if is_stop_requested(cfg):
        log("Stop requested right after model load; releasing VRAM and exiting cleanly.")
        del model
        gc.collect()
        torch.cuda.empty_cache()
        return EXIT_CLEAN_STOP

    # 5. Attach rsLoRA r=32 adapters using explicit regex guaranteeing Attention + all 40 shared_expert layers
    # Pass target_parameters=[] so Unsloth skips MoE routed-expert injection (mlp.experts.* cannot merge into IQ4_XS Shard 2).
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        use_rslora=use_rslora,
        bias="none",
        use_gradient_checkpointing="unsloth",
        target_modules=TARGET_REGEX,
        target_parameters=[],
        max_seq_length=max_seq_len,
        random_state=3407,
    )
    total_lora, shexp_lora = validate_peft_keys_and_coverage(model)
    log(f"Verified PEFT tensors: {total_lora} total LoRA params ({shexp_lora} shared_expert Q8_0 params), 0 unmapped.")

    active_model_path = Path(cfg.get("active_model_file", str(adapter_state.training_dir() / "state" / "active-model.json")))
    resume_peft, active_ver = resolve_compatible_promoted_peft(
        adapters_dir, lora_r, lora_alpha, use_rslora, active_model_path=active_model_path
    )
    if resume_peft is not None:
        from safetensors.torch import load_file

        sd = load_file(str(resume_peft / "adapter_model.safetensors"))
        set_peft_model_state_dict(model, sd)
        log(f"Resumed compatible rsLoRA weights from {resume_peft} (activeVersion={active_ver})")

    # 6. Build/verify frozen v2 anchor (64) + sealed blind audit (128) sets with exact tokenizer length cap
    test_path, test_count, audit_path, audit_count = dataset_stream.build_frozen_eval_sets(cfg, tokenizer=tokenizer)
    test_rows = load_jsonl_rows(test_path)
    audit_rows = load_jsonl_rows(audit_path)
    log(f"Loaded frozen v2 eval sets: anchor={len(test_rows)} ({test_path}), sealed_audit={len(audit_rows)} ({audit_path})")

    test_tensors = prepare_frozen_test_tensors(test_rows, tokenizer, eval_max_seq_len)
    audit_tensors = prepare_frozen_test_tensors(audit_rows, tokenizer, eval_max_seq_len)

    need_v2_baseline = (
        metrics.get("baseTestingLoss") is None
        or metrics.get("liveTestingLoss") is None
        or not metrics.get("liveTaskLosses")
    )
    if need_v2_baseline:
        update_status(
            status_path,
            stage="evaluating",
            stageIndex=4,
            stageDetail=f"Measuring v2 balanced baseline Testing Loss ({len(test_tensors)} anchor tasks)...",
            testRows=len(test_tensors),
            holdoutRows=len(test_tensors),
        )
        base_summary, t_sec = evaluate_testing_loss(
            model,
            test_tensors,
            pad_token_id=eval_pad_id,
            eval_batch_size=eval_batch_size,
            category_weights=eval_cat_weights,
        )
        t_loss = base_summary.macro_loss
        log(
            f"Baseline v2 anchor Testing Loss = {t_loss:.4f} (±{base_summary.ci95:.4f}, micro={base_summary.micro_loss:.4f}, "
            f"{t_sec}s across {base_summary.task_count} tasks) [{base_summary.category_compact_str()}]"
        )
        if metrics.get("baseTestingLoss") is None:
            metrics["baseTestingLoss"] = t_loss
        # Always anchor live & best to the measured v2 loss of the currently loaded live weights
        metrics["liveTestingLoss"] = t_loss
        metrics["bestTestingLoss"] = t_loss
        metrics["microTestingLoss"] = base_summary.micro_loss
        metrics["testingLossCi95"] = base_summary.ci95
        metrics["testingLossCategories"] = base_summary.to_status_categories()
        metrics["liveTaskLosses"] = dict(base_summary.task_losses)
        metrics["bestTaskLosses"] = dict(base_summary.task_losses)
        if not metrics["testingLossHistory"]:
            metrics["testingLossHistory"] = [t_loss]
            metrics["testingLossStepIndices"] = [max(0, len(metrics["lossHistory"]) - 1)]
        _atomic_write_json(metrics_path, metrics)
    elif (
        metrics.get("liveTestingLoss") is not None
        and (
            metrics.get("bestTestingLoss") is None
            or float(metrics["bestTestingLoss"]) < float(metrics["liveTestingLoss"]) - 1e-6
        )
    ):
        # Process starts from live weights (best_cpu_sd == live); bestTestingLoss cannot start below liveTestingLoss
        log(
            f"Re-anchoring stale bestTestingLoss ({metrics.get('bestTestingLoss')}) to loaded liveTestingLoss "
            f"({float(metrics['liveTestingLoss']):.4f}) at session start."
        )
        metrics["bestTestingLoss"] = float(metrics["liveTestingLoss"])
        metrics["bestTaskLosses"] = dict(metrics.get("liveTaskLosses") or {})
        _atomic_write_json(metrics_path, metrics)

    if (
        audit_tensors
        and (metrics.get("liveAuditTestingLoss") is None or not metrics.get("liveAuditTaskLosses"))
    ):
        update_status(
            status_path,
            stage="evaluating",
            stageIndex=4,
            stageDetail=f"Sealing 128-task Blind Audit baseline ({len(audit_tensors)} tasks)...",
        )
        audit_base, a_sec = evaluate_testing_loss(
            model,
            audit_tensors,
            pad_token_id=eval_pad_id,
            eval_batch_size=eval_batch_size,
            category_weights=eval_cat_weights,
        )
        log(
            f"Baseline 128-task Sealed Blind Audit = {audit_base.macro_loss:.4f} (±{audit_base.ci95:.4f}, "
            f"{a_sec}s across {audit_base.task_count} tasks) [{audit_base.category_compact_str()}]"
        )
        metrics["liveAuditTestingLoss"] = audit_base.macro_loss
        metrics["auditTestingLoss"] = audit_base.macro_loss
        metrics["liveAuditTaskLosses"] = dict(audit_base.task_losses)
        _atomic_write_json(metrics_path, metrics)
        update_status(
            status_path,
            testingLoss=metrics.get("liveTestingLoss"),
            baseTestingLoss=metrics.get("baseTestingLoss"),
            bestTestingLoss=metrics.get("bestTestingLoss"),
            liveTestingLoss=metrics.get("liveTestingLoss"),
            microTestingLoss=metrics.get("microTestingLoss"),
            testingLossCi95=metrics.get("testingLossCi95"),
            testingLossCategories=metrics.get("testingLossCategories") or {},
            auditTestingLoss=metrics.get("auditTestingLoss"),
            liveAuditTestingLoss=metrics.get("liveAuditTestingLoss"),
            evalSchemaVersion=eval_schema_version,
            testRows=len(test_tensors),
            holdoutRows=len(test_tensors),
        )

    best_cpu_sd = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
    best_candidate_dir: Optional[Path] = None
    best_candidate_version: Optional[str] = None
    has_unpromoted_best = False

    def save_best_peft(cand_ver: str) -> Path:
        nonlocal best_candidate_dir, best_candidate_version
        # Delete previous unpromoted candidate folder if we superseded it in-memory
        if best_candidate_dir is not None and best_candidate_dir.is_dir():
            if not (best_candidate_dir / "promoted.ok").is_file():
                sz = sum(f.stat().st_size for f in best_candidate_dir.rglob("*") if f.is_file())
                shutil.rmtree(best_candidate_dir, ignore_errors=True)
                metrics["diskFreedGb"] = round(float(metrics["diskFreedGb"]) + (sz / (1024**3)), 3)
        vdir = adapters_dir / cand_ver
        peft_dir = vdir / "peft"
        peft_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(peft_dir))
        tokenizer.save_pretrained(str(peft_dir))
        best_candidate_dir = vdir
        best_candidate_version = cand_ver
        return vdir

    round_num = int(metrics["round"])
    global_step = int(metrics["globalStep"])
    loss_history: List[float] = list(metrics.get("lossHistory", []))
    loss_step_indices: List[int] = list(metrics.get("lossStepIndices", []))
    test_loss_history: List[float] = list(metrics.get("testingLossHistory", []))
    test_step_indices: List[int] = list(metrics.get("testingLossStepIndices", []))
    if len(loss_step_indices) != len(loss_history):
        start_g = max(0, global_step - len(loss_history))
        loss_step_indices = [start_g + i for i in range(len(loss_history))]
    round_counter_session = 0
    prev_round_restored = bool(metrics.pop("pendingReloadRestored", False))
    prefetch_pool: Optional[ThreadPoolExecutor] = ThreadPoolExecutor(max_workers=1) if prefetch_enabled else None
    prefetch_future: Optional[Future] = None
    prefetched_round_num: Optional[int] = None
    try:
        while not is_stop_requested(cfg):
            if args.max_rounds > 0 and round_counter_session >= args.max_rounds:
                log(f"Reached --max-rounds={args.max_rounds}; exiting cleanly.")
                break

            round_num += 1
            round_counter_session += 1
            metrics["round"] = round_num

            fresh_path: Optional[Path] = None
            fresh_count = 0
            if prefetch_future is not None and prefetched_round_num == round_num:
                t_wait0 = time.time()
                round_path, row_count, src_breakdown, fresh_path, fresh_count = prefetch_future.result()
                prefetch_future = None
                prefetched_round_num = None
                log(
                    f"Consumed prefetched round {round_num} bundle "
                    f"(train={row_count} rows, fresh_eval={fresh_count} rows, wait={time.time() - t_wait0:.2f}s)"
                )
            else:
                update_status(
                    status_path,
                    state="running",
                    stage="prepare_dataset",
                    stageIndex=2,
                    stageTotal=5,
                    round=round_num,
                    stageDetail=f"Round {round_num}: Streaming fresh train chunk + {fresh_eval_size} unseen eval tasks...",
                    continuousEnabled=is_continuous_armed(cfg),
                    stopRequested=is_stop_requested(cfg),
                )
                round_path, row_count, src_breakdown, fresh_path, fresh_count = dataset_stream.fetch_round_bundle(
                    cfg, round_num, mark_inbox_consumed=True, gold_reuse_fraction=gold_reuse_fraction
                )

            # Kick off async prefetch for round_num + 1 (train chunk + rotating fresh eval slice) while GPU trains!
            should_prefetch_next = (
                prefetch_pool is not None
                and not is_stop_requested(cfg)
                and (args.max_rounds <= 0 or round_counter_session < args.max_rounds)
            )
            if should_prefetch_next:
                prefetched_round_num = round_num + 1
                prefetch_future = prefetch_pool.submit(
                    dataset_stream.fetch_round_bundle,
                    cfg,
                    prefetched_round_num,
                    True,
                    gold_reuse_fraction,
                )

            round_step_start = global_step
            round_losses: List[float] = []
            ran_steps = 0
            chunk_epochs: Optional[float] = None
            steps_this_round = round_steps
            try:
                rows = load_jsonl_rows(round_path)
                rows = fit_control.subsample_gold_rows(rows, gold_reuse_fraction, round_num)
                if not rows:
                    log(f"WARN: Round {round_num} produced 0 rows after filtering; skipping round cleanly.")
                    continue
                train_dataset = build_text_dataset(rows, tokenizer)
                if len(train_dataset) == 0:
                    log(f"WARN: Round {round_num} produced empty text dataset; skipping round cleanly.")
                    continue
                avg_seq_tokens = estimate_avg_tokens(train_dataset, tokenizer, max_seq_len)

                effective_bs = batch_size
                effective_ga = max(1, (8 // effective_bs))
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats(0)
                ckpt_tmp_dir = adapters_dir / "_checkpoints"
                ckpt_tmp_dir.mkdir(parents=True, exist_ok=True)

                sft_params = inspect.signature(SFTConfig.__init__).parameters
                steps_this_round = round_steps

                class ContinuousCallback(TrainerCallback):
                    def __init__(self, r_begin_step: int, r_steps: int, eff_bs: int, eff_ga: int) -> None:
                        self.r_begin_step = r_begin_step
                        self.r_steps = max(1, r_steps)
                        self.t0 = time.time()
                        self.samples_per_step = max(1, eff_bs * eff_ga)

                    def _check_stop(self, control: Any) -> bool:
                        if is_stop_requested(cfg):
                            control.should_training_stop = True
                            return True
                        return False

                    def on_step_end(self, cb_args, state, control, **kwargs):
                        stopped = self._check_stop(control)
                        step_in_round = int(state.global_step)
                        cur_global = self.r_begin_step + step_in_round
                        elapsed_round = max(1e-3, time.time() - self.t0)
                        eta_round = round(max(0.0, (self.r_steps - step_in_round) * (elapsed_round / max(1, step_in_round))), 1)
                        tps = round((step_in_round * self.samples_per_step * max(256.0, avg_seq_tokens)) / elapsed_round, 1)
                        pct = min(99, int(round((step_in_round / self.r_steps) * 100.0)))
                        update_status(
                            status_path,
                            state="running",
                            stage="train_lora",
                            stageIndex=3,
                            stageTotal=5,
                            round=round_num,
                            step=step_in_round,
                            totalSteps=self.r_steps,
                            progressPct=pct,
                            etaSec=eta_round,
                            trainTokensPerSec=tps,
                            samplesPerSec=round((step_in_round * self.samples_per_step) / elapsed_round, 3),
                            continuousEnabled=is_continuous_armed(cfg),
                            stopRequested=stopped or is_stop_requested(cfg),
                            stageDetail=(
                                f"Stopping at step end ({step_in_round}/{self.r_steps})..."
                                if stopped
                                else f"Round {round_num} • Step {step_in_round}/{self.r_steps} (rsLoRA r={lora_r} packed {max_seq_len})"
                            ),
                        )

                    def on_log(self, cb_args, state, control, logs=None, **kwargs):
                        if not isinstance(logs, dict):
                            return
                        self._check_stop(control)
                        lv = logs.get("loss")
                        lr_v = logs.get("learning_rate")
                        gn_v = logs.get("grad_norm")
                        patch: Dict[str, Any] = {
                            "state": "running",
                            "stage": "train_lora",
                            "stageIndex": 3,
                            "round": round_num,
                            "step": int(state.global_step),
                            "totalSteps": self.r_steps,
                            "continuousEnabled": is_continuous_armed(cfg),
                            "stopRequested": is_stop_requested(cfg),
                        }
                        if _is_finite(lr_v):
                            patch["learningRate"] = float(f"{float(lr_v):.8g}")
                        if _is_finite(gn_v):
                            patch["gradNorm"] = round(float(gn_v), 4)
                        if _is_finite(lv):
                            fval = round(float(lv), 4)
                            round_losses.append(fval)
                            loss_history.append(fval)
                            loss_step_indices.append(int(global_step + int(state.global_step) - 1))
                            if len(loss_history) > 120:
                                del loss_history[:-120]
                            if len(loss_step_indices) > 120:
                                del loss_step_indices[:-120]
                            if metrics.get("startLoss") is None:
                                metrics["startLoss"] = fval
                            if metrics.get("bestTrainLoss") is None or fval < float(metrics["bestTrainLoss"]):
                                metrics["bestTrainLoss"] = fval
                            patch["loss"] = fval
                            patch["startLoss"] = metrics["startLoss"]
                            patch["bestLoss"] = metrics["bestTrainLoss"]
                            patch["lossHistory"] = list(loss_history)
                            patch["lossStepIndices"] = list(loss_step_indices)
                            patch["lossHistoryStartStep"] = loss_step_indices[0] if loss_step_indices else 0
                            patch["stageDetail"] = f"Round {round_num} • Step {int(state.global_step)}/{self.r_steps} • loss={fval:.4f}"
                        update_status(status_path, **patch)

                def _run_sft_round(eff_bs: int, eff_ga: int) -> Tuple[int, int]:
                    sft_kwargs: Dict[str, Any] = {
                        "output_dir": str(ckpt_tmp_dir),
                        "per_device_train_batch_size": eff_bs,
                        "gradient_accumulation_steps": eff_ga,
                        "learning_rate": base_lr,
                        "max_steps": steps_this_round,
                        "logging_steps": 1,
                        "optim": "adamw_8bit",
                        "lr_scheduler_type": "cosine",
                        "warmup_ratio": 0.08,
                        "weight_decay": weight_decay,
                        "max_grad_norm": max_grad_norm,
                        "bf16": True,
                        "fp16": False,
                        "save_strategy": "no",
                        "report_to": [],
                        "dataset_text_field": "text",
                        "packing": packing,
                        "dataloader_num_workers": 0,
                        "seed": 3407 + round_num,
                    }
                    if "max_length" in sft_params:
                        sft_kwargs["max_length"] = max_seq_len
                    elif "max_seq_length" in sft_params:
                        sft_kwargs["max_seq_length"] = max_seq_len
                    if "eval_strategy" in sft_params:
                        sft_kwargs["eval_strategy"] = "no"

                    sft_config = SFTConfig(**sft_kwargs)
                    cb = ContinuousCallback(global_step, steps_this_round, eff_bs, eff_ga)
                    tr_params = inspect.signature(SFTTrainer.__init__).parameters
                    tr_kwargs: Dict[str, Any] = {
                        "model": model,
                        "args": sft_config,
                        "train_dataset": train_dataset,
                        "callbacks": [cb],
                    }
                    if "processing_class" in tr_params:
                        tr_kwargs["processing_class"] = tokenizer
                    else:
                        tr_kwargs["tokenizer"] = tokenizer
                    trainer = SFTTrainer(**tr_kwargs)
                    packed_len = max(1, len(trainer.train_dataset))
                    result = trainer.train()
                    ran = int(getattr(result, "global_step", 0) or 0)
                    del trainer
                    return ran, packed_len

                update_status(
                    status_path,
                    state="running",
                    stage="train_lora",
                    stageIndex=3,
                    stageTotal=5,
                    datasetRows=len(rows),
                    loraConfigSummary=f"rsLoRA r={lora_r} {gpu_layers_tag} pack={max_seq_len} bs={effective_bs}x{effective_ga} lr={base_lr:.1e}",
                    stageDetail=f"Round {round_num}: Training {steps_this_round} packed steps ({gpu_layers_tag} GPU)...",
                )

                while True:
                    try:
                        ran_steps, packed_len = _run_sft_round(effective_bs, effective_ga)
                        chunk_epochs = round((ran_steps * effective_bs * effective_ga) / max(1, packed_len), 3)
                        break
                    except Exception as oom_exc:
                        if not is_cuda_oom_error(oom_exc):
                            raise
                        log(f"CUDA OOM caught in round {round_num} ({type(oom_exc).__name__}: {oom_exc}) at bs={effective_bs}x{effective_ga}")
                        cuda_healthy = cleanup_cuda_memory()
                        if cuda_healthy and effective_bs > 1:
                            next_bs = max(1, effective_bs // 2)
                            next_ga = max(1, 8 // next_bs)
                            log(f"VRAM OOM at batch_size={effective_bs}; auto-falling back to batch_size={next_bs}, grad_accum={next_ga}")
                            batch_size = next_bs
                            effective_bs = next_bs
                            effective_ga = next_ga
                            metrics["effectiveBatchSize"] = next_bs
                            update_status(
                                status_path,
                                loraConfigSummary=f"rsLoRA r={lora_r} {gpu_layers_tag} pack={max_seq_len} bs={effective_bs}x{effective_ga} lr={base_lr:.1e}",
                            )
                        elif active_profile_idx + 1 < len(profiles):
                            next_name = str(profiles[active_profile_idx + 1].get("name", f"profile-{active_profile_idx + 1}"))
                            log(f"Requesting clean process-level VRAM step-down to profile '{next_name}' (exit {EXIT_OOM_STEPDOWN}).")
                            update_status(
                                status_path,
                                stage="train_lora",
                                stageDetail=f"CUDA OOM in round {round_num}; stepping down to '{next_name}'...",
                            )
                            return EXIT_OOM_STEPDOWN
                        else:
                            raise
                if torch.cuda.is_available():
                    peak_alloc = torch.cuda.max_memory_allocated(0) / (1024**3)
                    peak_res = torch.cuda.max_memory_reserved(0) / (1024**3)
                    log(f"Round {round_num} GPU peak VRAM: alloc={peak_alloc:.2f} GiB, reserved={peak_res:.2f} GiB ({gpu_layers_tag}, bs={effective_bs}x{effective_ga})")
                global_step += ran_steps
                metrics["globalStep"] = global_step
                del train_dataset, rows
            finally:
                # Auto-delete consumed round JSONL chunk & temp trainer checkpoints immediately after turn!
                freed_round = dataset_stream.cleanup_round_data(round_path, cfg)
                metrics["diskFreedGb"] = round(float(metrics["diskFreedGb"]) + (freed_round / (1024**3)), 3)
                gc.collect()
                torch.cuda.empty_cache()

            if ran_steps <= 0:
                dataset_stream.cleanup_fresh_eval_data(fresh_path)
                log(f"Round {round_num} stopped before step 1 (0 steps ran); skipping eval & fit update.")
                continue

            # Compute fast in-VRAM balanced Testing Loss (64 anchor + 32 brand-new rotating unseen tasks)
            update_status(
                status_path,
                state="evaluating",
                stage="evaluating_test",
                stageIndex=4,
                stageTotal=5,
                stageDetail=(
                    f"Round {round_num}: Evaluating {len(test_tensors)} balanced anchor + "
                    f"{fresh_count} brand-new unseen tasks (bs={eval_batch_size})..."
                ),
            )
            best_task_ref = metrics.get("bestTaskLosses") or metrics.get("liveTaskLosses") or {}
            try:
                anchor_summary, anchor_sec = evaluate_testing_loss(
                    model, test_tensors, pad_token_id=eval_pad_id, eval_batch_size=eval_batch_size,
                    category_weights=eval_cat_weights, ref_task_losses=best_task_ref,
                )
            except Exception as eval_exc:
                if is_cuda_oom_error(eval_exc):
                    log(f"Anchor eval CUDA OOM ({type(eval_exc).__name__}); exiting code {EXIT_OOM_STEPDOWN} for VRAM profile step-down.")
                    return EXIT_OOM_STEPDOWN
                raise

            fresh_summary: Optional[eval_metrics.EvalSummary] = None
            fresh_sec = 0.0
            try:
                if fresh_path is not None and fresh_path.is_file():
                    fresh_rows = load_jsonl_rows(fresh_path)
                    fresh_tensors = prepare_frozen_test_tensors(fresh_rows, tokenizer, eval_max_seq_len)
                    if fresh_tensors:
                        try:
                            fresh_summary, fresh_sec = evaluate_testing_loss(
                                model, fresh_tensors, pad_token_id=eval_pad_id,
                                eval_batch_size=eval_batch_size, category_weights=eval_cat_weights,
                            )
                        except Exception as fresh_exc:
                            if is_cuda_oom_error(fresh_exc):
                                log(f"Fresh eval CUDA OOM ({type(fresh_exc).__name__}); exiting code {EXIT_OOM_STEPDOWN} for VRAM step-down.")
                                return EXIT_OOM_STEPDOWN
                            raise
            finally:
                freed_fresh = dataset_stream.cleanup_fresh_eval_data(fresh_path)
                if freed_fresh > 0:
                    metrics["diskFreedGb"] = round(float(metrics["diskFreedGb"]) + (freed_fresh / (1024**3)), 3)

            test_loss = anchor_summary.macro_loss
            test_sec = round(anchor_sec + fresh_sec, 1)
            fresh_loss_val = fresh_summary.macro_loss if fresh_summary is not None else None
            anchor_fresh_drift: Optional[float] = None
            if fresh_loss_val is not None:
                anchor_fresh_drift, drift_ema = eval_metrics.compute_anchor_fresh_drift(
                    test_loss,
                    fresh_loss_val,
                    prev_drift_ema=metrics.get("anchorFreshDriftEma"),
                )
                metrics["anchorFreshDrift"] = anchor_fresh_drift
                metrics["anchorFreshDriftEma"] = drift_ema
                metrics["freshTestingLoss"] = fresh_loss_val

            metrics["microTestingLoss"] = anchor_summary.micro_loss
            metrics["testingLossCi95"] = anchor_summary.paired_ci95 if anchor_summary.paired_ci95 is not None else anchor_summary.ci95
            metrics["testingLossPairedSe"] = anchor_summary.paired_se
            metrics["testingLossPairedZ"] = anchor_summary.paired_z
            metrics["testingLossCategories"] = anchor_summary.to_status_categories()

            test_loss_history.append(test_loss)
            if len(test_loss_history) > 120:
                del test_loss_history[:-120]
            test_step_indices.append(max(0, int(global_step) - 1))
            if len(test_step_indices) > 120:
                del test_step_indices[:-120]

            prev_best = float(metrics.get("bestTestingLoss") or 999.0)
            live_test = float(metrics.get("liveTestingLoss") or prev_best)
            worse_streak_fired = False
            restored_this_round = False

            fresh_str = f"{fresh_loss_val:.4f} (drift={anchor_fresh_drift:+.4f})" if (fresh_loss_val is not None and anchor_fresh_drift is not None) else "n/a"
            ci_disp = metrics["testingLossCi95"] or anchor_summary.ci95
            log(
                f"Round {round_num} eval ({test_sec:.1f}s = anchor {anchor_sec:.1f}s + fresh {fresh_sec:.1f}s): "
                f"macro={test_loss:.4f} (±{ci_disp:.4f}, micro={anchor_summary.micro_loss:.4f}, fresh={fresh_str}) "
                f"[{anchor_summary.category_compact_str()}]"
            )

            is_better, better_reason = eval_metrics.is_statistically_better(anchor_summary, prev_best)
            if is_better:
                cand_ver = best_candidate_version or next_candidate_version(adapters_dir, metrics=metrics, active_version=active_ver)
                save_best_peft(cand_ver)
                best_cpu_sd = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
                metrics["bestTestingLoss"] = test_loss
                metrics["bestTaskLosses"] = dict(anchor_summary.task_losses)
                metrics["improvedSincePromote"] = int(metrics.get("improvedSincePromote", 0)) + 1
                metrics["worseStreak"] = 0
                has_unpromoted_best = True
                log(
                    f"Round {round_num} IMPROVED Testing Loss: {prev_best:.4f} -> {test_loss:.4f} ({better_reason}, "
                    f"live={live_test:.4f}, improved_rounds={metrics['improvedSincePromote']}, freed={metrics['diskFreedGb']:.2f} GB)"
                )
            else:
                metrics["worseStreak"] = int(metrics.get("worseStreak", 0)) + 1
                log(
                    f"Round {round_num} Testing Loss did not beat best ({test_loss:.4f} vs best={prev_best:.4f}, "
                    f"{better_reason}, worse_streak={metrics['worseStreak']}/{max_worse_streak})"
                )
                if int(metrics["worseStreak"]) >= max_worse_streak:
                    worse_streak_fired = True
                    metrics["worseStreak"] = 0

            # Pure-Python fit detection & bounded auto-controller (sigma_floor respects measured paired SE)
            t_fit0 = time.perf_counter()
            tr_late, tr_mean = fit_control.compute_train_stats(round_losses)
            obs = fit_control.RoundObs(
                round=round_num,
                step_start=round_step_start,
                step_end=max(round_step_start, global_step - 1),
                steps_ran=ran_steps,
                steps_planned=steps_this_round,
                train_late=tr_late,
                train_mean=tr_mean,
                test_loss=test_loss,
                lr=base_lr,
                wd=weight_decay,
                round_steps=steps_this_round,
                reuse=gold_reuse_fraction,
                chunk_epochs=chunk_epochs,
                restored=prev_round_restored,
                is_baseline=False,
            )
            eff_sigma_floor = max(fit_cfg.sigma_floor, float(anchor_summary.paired_se or 0.0))
            round_fit_cfg = dc_replace(fit_cfg, sigma_floor=eff_sigma_floor) if eff_sigma_floor > fit_cfg.sigma_floor else fit_cfg
            fit_env, fit_verdict, fit_decision = fit_control.step_fit_envelope(
                fit_env, obs, worse_streak_fired, round_fit_cfg
            )
            fit_ms = (time.perf_counter() - t_fit0) * 1000.0

            if fit_cfg.mode == "act":
                if fit_decision.restore_best:
                    set_peft_model_state_dict(model, best_cpu_sd)
                    restored_this_round = True
                base_lr = float(fit_decision.levers["lr"])
                weight_decay = float(fit_decision.levers["wd"])
                round_steps = int(fit_decision.levers["round_steps"])
                gold_reuse_fraction = float(fit_decision.levers["reuse"])
            elif worse_streak_fired:
                set_peft_model_state_dict(model, best_cpu_sd)
                restored_this_round = True
                base_lr = max(min_lr, base_lr * lr_decay)
                log(f"Observe-mode overfit guard: restored best PEFT weights & decayed LR -> {base_lr:.2e}")
            prev_round_restored = restored_this_round

            gd_str = f"{fit_verdict.signals.gap_delta:+.3f}" if fit_verdict.signals.gap_delta is not None else "n/a"
            log(
                f"[fit] R{round_num} state={fit_verdict.state}"
                f"{'/' + fit_verdict.subtype if fit_verdict.subtype else ''} "
                f"conf={fit_verdict.confidence:.2f} gap_delta={gd_str} sigma={fit_verdict.signals.sigma:.4f} "
                f"phase={fit_env['controller'].phase} ({fit_ms:.1f}ms)"
            )
            if fit_decision.event is not None:
                log(f"[fit-control] {fit_decision.event.label()}")

            metrics["currentLr"] = base_lr
            metrics["currentWeightDecay"] = weight_decay
            metrics["currentRoundSteps"] = round_steps
            metrics["currentReuseFraction"] = gold_reuse_fraction
            metrics["lossHistory"] = list(loss_history)
            metrics["lossStepIndices"] = list(loss_step_indices)
            metrics["lossHistoryStartStep"] = loss_step_indices[0] if loss_step_indices else 0
            metrics["testingLossHistory"] = list(test_loss_history)
            metrics["testingLossStepIndices"] = list(test_step_indices)
            metrics["fit"] = fit_control.serialize_fit_envelope(fit_env)
            _atomic_write_json(metrics_path, metrics)

            fit_status_payload = fit_control.build_status_payload(fit_env, fit_verdict, fit_cfg)
            update_status(
                status_path,
                testingLoss=test_loss,
                evalLoss=test_loss,
                baseTestingLoss=metrics.get("baseTestingLoss"),
                bestTestingLoss=metrics.get("bestTestingLoss"),
                liveTestingLoss=metrics.get("liveTestingLoss"),
                microTestingLoss=metrics.get("microTestingLoss"),
                freshTestingLoss=metrics.get("freshTestingLoss"),
                testingLossCi95=metrics.get("testingLossCi95"),
                testingLossPairedSe=metrics.get("testingLossPairedSe"),
                testingLossPairedZ=metrics.get("testingLossPairedZ"),
                testingLossCategories=metrics.get("testingLossCategories") or {},
                auditTestingLoss=metrics.get("auditTestingLoss"),
                liveAuditTestingLoss=metrics.get("liveAuditTestingLoss"),
                auditPairedSe=metrics.get("auditPairedSe"),
                auditPairedZ=metrics.get("auditPairedZ"),
                anchorFreshDrift=metrics.get("anchorFreshDrift"),
                anchorFreshDriftEma=metrics.get("anchorFreshDriftEma"),
                evalSchemaVersion=eval_schema_version,
                testingLossHistory=list(test_loss_history),
                testingLossStepIndices=list(test_step_indices),
                lossStepIndices=list(loss_step_indices),
                lossHistoryStartStep=loss_step_indices[0] if loss_step_indices else 0,
                consecutiveRejections=int(metrics.get("consecutiveRejections", 0) or 0),
                maxConsecutiveRejections=int(cfg.get("max_consecutive_rejections", 3)),
                loopHealth=("paused_rejections" if int(metrics.get("consecutiveRejections", 0) or 0) >= int(cfg.get("max_consecutive_rejections", 3)) else ("rejection_streak" if int(metrics.get("consecutiveRejections", 0) or 0) > 0 else "healthy")),
                globalStep=int(global_step),
                completedRounds=int(round_num),
                highestVersionNum=int(metrics.get("highestVersionNum", 0) or 0),
                candidateVersion=best_candidate_version or "",
                evalLossHistory=list(test_loss_history),
                improvedSincePromote=int(metrics.get("improvedSincePromote", 0)),
                diskFreedGb=round(float(metrics["diskFreedGb"]), 2),
                adapterVersion=best_candidate_version or active_ver,
                continuousEnabled=is_continuous_armed(cfg),
                stopRequested=is_stop_requested(cfg),
                learningRate=base_lr,
                weightDecay=weight_decay,
                roundSteps=round_steps,
                reuseFraction=gold_reuse_fraction,
                fit=fit_status_payload,
                fitTimeline=list(fit_env["timeline"]),
            )

            def _run_sealed_blind_audit_and_stage(trigger_label: str) -> bool:
                """Restore best_cpu_sd, run the 128-task sealed blind audit, and write pending-promotion.json only if it passes."""
                nonlocal has_unpromoted_best, best_candidate_dir, best_candidate_version
                if best_candidate_dir is None or best_candidate_version is None:
                    return False
                set_peft_model_state_dict(model, best_cpu_sd)
                audit_summary: Optional[eval_metrics.EvalSummary] = None
                if audit_tensors:
                    update_status(
                        status_path,
                        state="evaluating",
                        stage="evaluating_test",
                        stageIndex=4,
                        stageTotal=5,
                        stageDetail=f"Running 128-task Sealed Blind Audit before promotion ({best_candidate_version})...",
                    )
                    audit_summary, a_sec = evaluate_testing_loss(
                        model,
                        audit_tensors,
                        pad_token_id=eval_pad_id,
                        eval_batch_size=eval_batch_size,
                        category_weights=eval_cat_weights,
                        ref_task_losses=metrics.get("liveAuditTaskLosses") or {},
                    )
                    live_audit_val = metrics.get("liveAuditTestingLoss")
                    regressed, audit_reason = eval_metrics.is_audit_regressed(audit_summary, live_audit_val)
                    metrics["auditTestingLoss"] = audit_summary.macro_loss
                    metrics["auditPairedSe"] = audit_summary.paired_se
                    metrics["auditPairedZ"] = audit_summary.paired_z
                    _atomic_write_json(metrics_path, metrics)
                    update_status(
                        status_path,
                        auditTestingLoss=audit_summary.macro_loss,
                        liveAuditTestingLoss=live_audit_val,
                        auditPairedSe=audit_summary.paired_se,
                        auditPairedZ=audit_summary.paired_z,
                    )
                    if regressed:
                        log(
                            f"[audit-guard] BLOCKED {trigger_label} promotion of {best_candidate_version}: {audit_reason} "
                            f"(audit={audit_summary.macro_loss:.4f} vs live_audit={live_audit_val}) "
                            f"[{audit_summary.category_compact_str()}]"
                        )
                        if best_candidate_dir.is_dir() and not (best_candidate_dir / "promoted.ok").is_file():
                            _, q_freed = adapter_state.quarantine_rejected_adapter(
                                adapters_dir,
                                str(best_candidate_version),
                                {
                                    "stage": "sealed_blind_audit",
                                    "reason": audit_reason,
                                    "auditLoss": audit_summary.macro_loss,
                                    "liveAuditLoss": live_audit_val,
                                    "auditPairedZ": audit_summary.paired_z,
                                },
                                keep_rejected_count=int(cfg.get("keep_rejected_count", 2)),
                            )
                            metrics["diskFreedGb"] = round(float(metrics["diskFreedGb"]) + q_freed, 3)
                        best_candidate_dir = None
                        best_candidate_version = None
                        has_unpromoted_best = False
                        metrics["improvedSincePromote"] = 0
                        _atomic_write_json(metrics_path, metrics)
                        return False
                    log(
                        f"[audit-guard] PASSED 128-task Blind Audit ({a_sec:.1f}s): "
                        f"audit={audit_summary.macro_loss:.4f} vs live_audit={live_audit_val} ({audit_reason}) "
                        f"[{audit_summary.category_compact_str()}]"
                    )

                _atomic_write_json(
                    pending_path,
                    {
                        "version": best_candidate_version,
                        "testingLoss": float(metrics.get("bestTestingLoss") or 0.0),
                        "round": round_num,
                        "peftDir": str(best_candidate_dir / "peft"),
                        "auditLoss": audit_summary.macro_loss if audit_summary is not None else None,
                        "liveAuditLoss": metrics.get("liveAuditTestingLoss"),
                        "auditPairedSe": audit_summary.paired_se if audit_summary is not None else None,
                        "auditPairedZ": audit_summary.paired_z if audit_summary is not None else None,
                        "valTaskLosses": metrics.get("bestTaskLosses") or {},
                        "auditTaskLosses": audit_summary.task_losses if audit_summary is not None else {},
                    },
                )
                return True

            # Decide smart-batched promotion or stop finalization
            best_test = float(metrics["bestTestingLoss"])
            improved_cnt = int(metrics.get("improvedSincePromote", 0))
            should_promote_batch = (
                has_unpromoted_best
                and (round_counter_session >= min_rounds_before_promote)
                and (((live_test - best_test) >= promo_delta) or (improved_cnt >= promo_max_rounds))
            )

            if is_stop_requested(cfg):
                if has_unpromoted_best and best_candidate_dir is not None:
                    log(
                        f"Stop requested with unpromoted best improvement ({best_candidate_version}: "
                        f"testingLoss {live_test:.4f} -> {best_test:.4f}); running Sealed Blind Audit before promotion."
                    )
                    if _run_sealed_blind_audit_and_stage("stop"):
                        return EXIT_PROMOTE_AND_STOP
                    return EXIT_CLEAN_STOP
                log("Stop requested cleanly; no pending unpromoted improvement.")
                return EXIT_CLEAN_STOP

            if should_promote_batch and best_candidate_dir is not None:
                log(
                    f"Smart promotion threshold reached ({best_candidate_version}: "
                    f"live={live_test:.4f} -> best={best_test:.4f}, improved_rounds={improved_cnt}); "
                    f"running 128-task Sealed Blind Audit..."
                )
                if _run_sealed_blind_audit_and_stage("batch"):
                    log("Blind Audit passed; exiting code 42 to free 100% VRAM and promote to Ollama.")
                    return EXIT_PROMOTE_AND_CONTINUE
                # Blind Audit blocked promotion (exam overfitting guard): keep training cleanly!

        if has_unpromoted_best and best_candidate_dir is not None and (args.max_rounds <= 0 or is_stop_requested(cfg) or getattr(args, "stage_on_exit", False)):
            if _run_sealed_blind_audit_and_stage("exit"):
                return EXIT_PROMOTE_AND_STOP if (is_stop_requested(cfg) or getattr(args, "stage_on_exit", False)) else EXIT_PROMOTE_AND_CONTINUE
        return EXIT_CLEAN_STOP
    finally:
        # Clean up any unused prefetched round bundle & thread pool
        if prefetch_future is not None:
            try:
                if prefetch_future.done():
                    pf_path, _, _, pf_fresh_path, _ = prefetch_future.result(timeout=1.0)
                    dataset_stream.cleanup_round_data(pf_path, cfg)
                    dataset_stream.cleanup_fresh_eval_data(pf_fresh_path)
                else:
                    prefetch_future.cancel()
            except Exception:
                pass
        if prefetch_pool is not None:
            try:
                prefetch_pool.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
        # Ensure clean memory & GPU release before returning to supervisor
        try:
            dataset_stream.cleanup_round_data(None, cfg)
        except Exception:
            pass
        try:
            del model
        except Exception:
            pass
        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Persistent in-VRAM continuous rsLoRA trainer for Qwen4-35B-A3B")
    p.add_argument("--config", default=r"A:\qwen4-lora\config.json")
    p.add_argument("--max-rounds", type=int, default=0, help="Optional cap for bounded testing (0 = infinite)")
    p.add_argument("--profile-index", type=int, default=0, help="Starting index into gpu_saturation_profiles")
    p.add_argument("--stage-on-exit", action="store_true", help="Stage unpromoted best candidate for export/eval when --max-rounds exits")
    return p


def main() -> int:
    args = build_parser().parse_args()
    return run_continuous(args)


if __name__ == "__main__":
    raise SystemExit(main())
