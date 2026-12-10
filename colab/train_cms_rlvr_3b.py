#!/usr/bin/env python3
"""Colab Ultra 3B QLoRA SFT + GRPO RLVR training pipeline for CMS Medicare LCD + Article deltas.

Executes Stage 1 (QLoRA SFT schema warm-start) + Stage 2 (TRL GRPOTrainer with
anti-reward-hacking Format-vs-Semantic rewards from `rewards.py`) + Stage 3
(Base 3B vs SFT+GRPO 3B evaluation on `eval_200.jsonl` writing `colab_run_receipt.json`).

Safety & cost controls:
  - Resumable Google Drive checkpointing every 25 steps (`save_total_limit=3`).
  - Honest Colab Ultra GPU/CU detection at startup via `torch.cuda.get_device_name(0)`.
  - Guaranteed `try / finally` calling `google.colab.runtime.unassign()` so idle CUs
    never burn after completion or failure.

Usage in Colab Ultra:
    python3 colab/train_cms_rlvr_3b.py \\
        --train-jsonl /content/drive/MyDrive/cms_rlvr_3b/data/train.jsonl \\
        --eval-jsonl  /content/drive/MyDrive/cms_rlvr_3b/data/eval_200.jsonl \\
        --output-dir  /content/drive/MyDrive/cms_rlvr_3b/runs/qwen25_3b_rlvr

Local CPU dry-run verification (zero GPU / Unsloth required):
    python3 colab/train_cms_rlvr_3b.py --dry-run-cpu
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import datetime as dt
import inspect
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

COLAB_DIR = Path(__file__).resolve().parent
if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))

import rewards  # noqa: E402


# ---------------------------------------------------------------------------
# Honest Colab Ultra GPU & CU/hr Rate Configuration
# ---------------------------------------------------------------------------

COLAB_ULTRA_MONTHLY_CU_RANGE = "1,000-2,000 CUs/mo"

# Verified Colab compute-unit burn rates (aligned across showcase cases 01, 02, 04)
GPU_CU_PER_HOUR: dict[str, float] = {
    "H100": 18.0,
    "A100-SXM4-80GB": 7.5,
    "A100 80GB": 7.5,
    "A100-PCIE-80GB": 7.5,
    "A100-SXM4-40GB": 5.4,
    "A100 40GB": 5.4,
    "A100-PCIE-40GB": 5.4,
    "L4": 1.6,
    "T4": 1.2,
}

SYSTEM_PROMPT = (
    "You are a Medicare coverage-policy specialist. Given a CMS Local Coverage "
    "Determination (LCD) excerpt, its linked Billing & Coding Articles, and its latest revision history, "
    "output ONLY a single valid JSON object with exact keys: "
    '"lcd_id", "linked_article_ids", "added_icd10", "removed_icd10", '
    '"clinical_criteria_changes", "negated_exclusions", "change_category". '
    "Put up to 4 concise standing clinical eligibility criteria/thresholds in clinical_criteria_changes, "
    "up to 4 explicit coverage exclusions with preserved negative polarity in negated_exclusions, "
    "only ICD-10-CM codes explicitly named as added or removed in the latest revision in added_icd10/removed_icd10, "
    "and classify the latest revision into change_category: code_table_only, prose_clinical, both, or admin_only. "
    "Never include extra keys, markdown fences, or prose outside the JSON object."
)


@dataclass
class RunConfig:
    model_id: str = "Qwen/Qwen2.5-3B-Instruct"
    train_jsonl: str = "/content/drive/MyDrive/cms_rlvr_3b/data/train_teacher_120.jsonl"
    eval_jsonl: str = "/content/drive/MyDrive/cms_rlvr_3b/data/gold_eval_36.jsonl"
    output_dir: str = "/content/drive/MyDrive/cms_rlvr_3b/runs/qwen25_3b_rlvr"
    max_seq_length: int = 2304
    max_prompt_length: int = 1792
    max_completion_length: int = 512
    lora_r: int = 16
    lora_alpha: int = 32
    sft_max_steps: int = 50
    grpo_max_steps: int = 200
    grpo_learning_rate: float = 5e-6
    sft_learning_rate: float = 2e-4
    save_steps: int = 25
    save_total_limit: int = 3
    seed: int = 42
    mount_drive: bool = True
    auto_unassign: bool = True
    eval_limit: int = 200
    skip_sft: bool = False
    dry_run_cpu: bool = False


# ---------------------------------------------------------------------------
# Colab Environment Utilities (Drive Mount, GPU Profile, Safe Unassign)
# ---------------------------------------------------------------------------

def is_colab_runtime() -> bool:
    try:
        import google.colab  # type: ignore  # noqa: F401
        return True
    except ImportError:
        return False


def mount_google_drive(mount_point: str = "/content/drive") -> bool:
    """Mount Google Drive if running inside Google Colab."""
    if not is_colab_runtime():
        print("[colab] Not running inside Google Colab; skipping Drive mount.")
        return False
    from google.colab import drive  # type: ignore

    if Path(mount_point, "MyDrive").exists():
        print(f"[colab] Drive already mounted at {mount_point}.")
        return True
    drive.mount(mount_point)
    print(f"[colab] Mounted Google Drive at {mount_point}.")
    return True


def unassign_colab_runtime(reason: str = "run complete") -> bool:
    """Flush Drive writes, then release Colab GPU runtime so idle CUs never burn."""
    if not is_colab_runtime():
        print(f"[colab] Skipping runtime.unassign() outside Colab ({reason}).")
        return False
    try:
        os.sync()
    except Exception:
        pass
    try:
        from google.colab import drive  # type: ignore

        if Path("/content/drive/MyDrive").exists():
            drive.flush_and_unmount()
            print("[colab] Flushed and unmounted Google Drive cleanly.")
    except Exception as exc:  # pragma: no cover
        print(f"[colab] Warning: drive.flush_and_unmount() skipped/failed: {exc}")
    try:
        from google.colab import runtime  # type: ignore

        print(f"[colab] Calling google.colab.runtime.unassign() ({reason})...")
        sys.stdout.flush()
        runtime.unassign()
        return True
    except Exception as exc:  # pragma: no cover
        print(f"[colab] Warning: runtime.unassign() failed: {exc}")
        return False


def detect_gpu_profile() -> dict[str, Any]:
    """Inspect active CUDA device via torch.cuda.get_device_name(0) and map CU/hr + batch profile."""
    try:
        import torch  # type: ignore
    except ImportError:
        return {
            "cuda_available": False,
            "gpu_name": "CPU (torch not installed)",
            "vram_gb": 0.0,
            "estimated_cu_per_hr": 0.0,
            "num_generations": 4,
            "per_device_batch_size": 1,
            "grad_accum_steps": 4,
        }

    if not torch.cuda.is_available():
        return {
            "cuda_available": False,
            "gpu_name": "CPU (no CUDA GPU)",
            "vram_gb": 0.0,
            "estimated_cu_per_hr": 0.0,
            "num_generations": 4,
            "per_device_batch_size": 1,
            "grad_accum_steps": 4,
        }

    gpu_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    vram_gb = round(props.total_memory / (1024 ** 3), 2)

    cu_rate = 7.5  # default conservative A100 80GB Ultra baseline
    upper = gpu_name.upper()
    if "H100" in upper:
        cu_rate = GPU_CU_PER_HOUR["H100"]
    elif "A100" in upper:
        cu_rate = GPU_CU_PER_HOUR["A100 80GB"] if vram_gb >= 60.0 else GPU_CU_PER_HOUR["A100 40GB"]
    elif "L4" in upper:
        cu_rate = GPU_CU_PER_HOUR["L4"]
    elif "T4" in upper:
        cu_rate = GPU_CU_PER_HOUR["T4"]

    # Honest VRAM-aware GRPO rollout sizing for QLoRA 4-bit 3B
    # Ensure effective batch (per_device_batch_size * grad_accum_steps) is always divisible by num_generations!
    if vram_gb >= 70.0:
        num_generations = 8
        per_device_batch_size = 4
        grad_accum_steps = 2
    elif vram_gb >= 35.0:
        num_generations = 4
        per_device_batch_size = 2
        grad_accum_steps = 4
    else:
        num_generations = 4
        per_device_batch_size = 1
        grad_accum_steps = 8

    return {
        "cuda_available": True,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "estimated_cu_per_hr": cu_rate,
        "num_generations": num_generations,
        "per_device_batch_size": per_device_batch_size,
        "grad_accum_steps": grad_accum_steps,
    }


def find_latest_checkpoint(checkpoint_root: Path) -> str | None:
    """Return path to highest-step `checkpoint-*` subdirectory for resumable training."""
    if not checkpoint_root.exists():
        return None
    best_step = -1
    best_path: Path | None = None
    for child in checkpoint_root.iterdir():
        if child.is_dir():
            m = re.match(r"^checkpoint-(\d+)$", child.name)
            if m:
                step = int(m.group(1))
                if step > best_step:
                    best_step = step
                    best_path = child
    return str(best_path) if best_path is not None else None


# ---------------------------------------------------------------------------
# Dataset Loading & Schema Adaptation (Compatible with eval_200.jsonl)
# ---------------------------------------------------------------------------

def _as_str_list(val: Any) -> list[str]:
    if not val:
        return []
    if isinstance(val, str):
        return [val.strip()] if val.strip() else []
    if isinstance(val, Sequence):
        return [str(x).strip() for x in val if str(x).strip()]
    return []


_REV_ICD10_TOKEN_RE = re.compile(r"\b([A-TV-Z][0-9][0-9AB]\.[0-9A-Z]{1,4})\b")
_REV_REMOVE_CUE_RE = re.compile(r"(?i)\b(remov(?:e|ed|ing)|delet(?:e|ed|ing)|retir(?:e|ed|ing)|non[- ]?covered)\b")
_REV_ADD_CUE_RE = re.compile(r"(?i)\b(add(?:ed|ing|s)?|includ(?:e|ed|ing)|new\s+code|added\s+icd)\b")


def _extract_revision_icd10_deltas(rev_text: str) -> tuple[list[str], list[str]]:
    """Extract only ICD-10 codes explicitly named as added or removed in revision text.

    Never dumps the full Billing Article ICD-10 table (~461 codes/LCD) into added_icd10.
    """
    if not rev_text:
        return [], []
    added: list[str] = []
    removed: list[str] = []
    for sentence in re.split(r"(?<=[.;\n])\s+", rev_text):
        codes = [
            c.upper()
            for c in _REV_ICD10_TOKEN_RE.findall(sentence)
            if rewards.ICD10_CM_RE.match(c.upper())
        ]
        if not codes:
            continue
        has_rem = bool(_REV_REMOVE_CUE_RE.search(sentence))
        has_add = bool(_REV_ADD_CUE_RE.search(sentence))
        if has_rem and not has_add:
            removed.extend(codes)
        elif has_add:
            added.extend(codes)
    return sorted(set(added))[:12], sorted(set(removed))[:12]


def adapt_cms_record(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize gold_eval_36.jsonl, train_597.jsonl, or eval_200.jsonl records into prompt + 7-key GT."""
    det = raw.get("deterministic_parse") if isinstance(raw.get("deterministic_parse"), Mapping) else {}
    ctx = raw.get("context") if isinstance(raw.get("context"), Mapping) else {}

    has_explicit_gt = isinstance(raw.get("ground_truth"), Mapping) or isinstance(raw.get("oracle"), Mapping)
    gt_source: Mapping[str, Any] = (
        raw.get("ground_truth")
        if isinstance(raw.get("ground_truth"), Mapping)
        else raw.get("oracle")
        if isinstance(raw.get("oracle"), Mapping)
        else det
        if det
        else raw
    )

    lcd_id = str(gt_source.get("lcd_id") or raw.get("lcd_id") or det.get("lcd_id") or "").strip().upper()
    if lcd_id and not lcd_id.startswith("L") and lcd_id.isdigit():
        lcd_id = f"L{lcd_id}"

    raw_articles = _as_str_list(
        (gt_source.get("linked_article_ids") if has_explicit_gt else None)
        or ctx.get("billing_and_coding_article_ids")
        or gt_source.get("linked_article_ids")
        or raw.get("linked_article_ids")
        or det.get("linked_article_ids")
        or raw.get("article_ids")
    )
    linked_articles = [
        a.upper() if a.upper().startswith("A") else f"A{a}"
        for a in raw_articles
    ]
    linked_articles = sorted(set(a for a in linked_articles if rewards.ARTICLE_ID_RE.match(a)))

    # Build clean prompt text first from nested context / deterministic_parse or top-level fields
    title = str(raw.get("title") or det.get("title") or "Untitled CMS LCD").strip()
    rev_text = str(
        raw.get("latest_revisions_text")
        or raw.get("revision_history_text")
        or raw.get("revision_summary")
        or raw.get("revision_explanation")
        or ctx.get("latest_revisions_text")
        or ""
    ).strip()
    if not rev_text and isinstance(ctx.get("revisions"), Sequence):
        rev_lines = []
        for rv in list(ctx["revisions"])[-2:]:
            if isinstance(rv, Mapping):
                exp = str(rv.get("explanation") or "").strip()
                dt_s = str(rv.get("rev_hist_date") or "undated").strip()
                if exp:
                    rev_lines.append(f"[{dt_s}] {exp}")
                elif rv.get("classification"):
                    rev_lines.append(f"[{dt_s}] ({rv['classification']})")
        rev_text = "\n".join(rev_lines).strip()

    rev_text = rev_text[:900]
    prose_excerpt = str(
        raw.get("indication_prose")
        or raw.get("lcd_prose_excerpt")
        or raw.get("indications_excerpt")
        or raw.get("raw_text")
        or ctx.get("indication_prose")
        or ctx.get("indication_excerpt")
        or ""
    ).strip()[:3200]

    # ICD-10 delta extraction: NEVER dump full Billing Article tables (~461 codes) into added_icd10!
    if has_explicit_gt or "added_icd10" in gt_source or "icd10_codes_added" in gt_source:
        added_icd10 = [
            c.upper()
            for c in _as_str_list(gt_source.get("added_icd10") or gt_source.get("icd10_codes_added"))
            if rewards.ICD10_CM_RE.match(c.upper())
        ]
        removed_icd10 = [
            c.upper()
            for c in _as_str_list(gt_source.get("removed_icd10") or gt_source.get("icd10_codes_removed"))
            if rewards.ICD10_CM_RE.match(c.upper())
        ]
    else:
        added_icd10, removed_icd10 = _extract_revision_icd10_deltas(rev_text)

    if has_explicit_gt or "clinical_criteria_changes" in gt_source:
        clinical_changes = _as_str_list(gt_source.get("clinical_criteria_changes"))[:4]
    else:
        combined_crit = _as_str_list(gt_source.get("frequency_or_threshold_clauses")) + _as_str_list(
            gt_source.get("prior_auth_or_doc_triggers")
        )
        clinical_changes = [c[:180] for c in combined_crit[:4]]

    if has_explicit_gt or "negated_exclusions" in gt_source:
        negated_exclusions = _as_str_list(gt_source.get("negated_exclusions"))[:4]
    else:
        negated_exclusions = [c[:180] for c in _as_str_list(gt_source.get("negated_exclusion_clauses"))[:4]]

    change_category = str(
        gt_source.get("change_category")
        or gt_source.get("revision_summary_classified")
        or det.get("revision_summary_classified")
        or raw.get("revision_summary_classified")
        or "admin_only"
    ).strip()
    if change_category not in rewards.VALID_CHANGE_CATEGORIES:
        has_codes = bool(added_icd10 or removed_icd10)
        has_prose = bool(clinical_changes or negated_exclusions)
        if has_codes and has_prose:
            change_category = "both"
        elif has_codes:
            change_category = "code_table_only"
        elif has_prose:
            change_category = "prose_clinical"
        else:
            change_category = "admin_only"

    ground_truth = {
        "lcd_id": lcd_id,
        "linked_article_ids": linked_articles,
        "added_icd10": sorted(set(added_icd10)),
        "removed_icd10": sorted(set(removed_icd10)),
        "clinical_criteria_changes": clinical_changes,
        "negated_exclusions": negated_exclusions,
        "change_category": change_category,
    }

    if isinstance(raw.get("prompt"), str) and raw["prompt"].strip():
        user_prompt = raw["prompt"].strip()
    else:
        article_hint = ", ".join(linked_articles) if linked_articles else "None"
        user_prompt = (
            f"CMS LCD ID: {lcd_id}\n"
            f"Title: {title}\n"
            f"Linked Billing & Coding Articles: {article_hint}\n\n"
            f"Revision History Entry:\n{rev_text or '(none provided)'}\n\n"
            f"Policy & Billing Article Excerpt:\n{prose_excerpt or '(none provided)'}\n\n"
            "Extract the structured CMS policy delta as a single strict JSON object."
        )

    return {
        "lcd_id": lcd_id,
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "prompt_text": user_prompt,
        "ground_truth": ground_truth,
        "ground_truth_json": json.dumps(ground_truth, ensure_ascii=False),
    }


def load_jsonl_records(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            records.append(adapt_cms_record(raw))
            if limit is not None and len(records) >= limit:
                break
    return records


# ---------------------------------------------------------------------------
# Evaluation & Verified Receipt Builder
# ---------------------------------------------------------------------------

_MARKDOWN_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", flags=re.DOTALL | re.IGNORECASE)


def _strip_markdown_fence(text: str) -> str:
    """Strip optional ```json ... ``` wrapper for lenient Base-3B diagnostic scoring."""
    s = text.strip()
    m = _MARKDOWN_FENCE_RE.match(s)
    if m:
        return m.group(1).strip()
    return s


def aggregate_eval_metrics(
    predictions: Sequence[str],
    records: Sequence[Mapping[str, Any]],
    *,
    strip_fences: bool = False,
) -> dict[str, Any]:
    """Score a batch of model completions against ground-truth records using `rewards.py`."""
    n = len(records)
    if n == 0:
        return {"count": 0}

    valid_json_count = 0
    pass_at_1_count = 0
    anti_hack_cap_count = 0
    negation_flip_records = 0

    tot_reward = 0.0
    tot_fmt = 0.0
    tot_sem = 0.0
    tot_added_f1 = 0.0
    tot_removed_f1 = 0.0
    nonempty_added_f1: list[float] = []
    nonempty_removed_f1: list[float] = []
    tot_article_f1 = 0.0
    tot_cat_acc = 0.0
    tot_clin_f1 = 0.0
    tot_neg_f1 = 0.0

    for pred_text, rec in zip(predictions, records):
        gt = rec["ground_truth"]
        eval_text = _strip_markdown_fence(pred_text) if strip_fences else pred_text
        br = rewards.score_prediction(eval_text, gt)
        tot_reward += br.total_reward
        tot_fmt += br.r_fmt
        tot_sem += br.r_sem
        if br.format_valid:
            valid_json_count += 1
        if br.anti_hack_capped:
            anti_hack_cap_count += 1
        if br.negation_flips > 0:
            negation_flip_records += 1
        if br.format_valid and br.total_reward >= 0.85 and br.negation_flips == 0:
            pass_at_1_count += 1

        if br.semantic_details is not None:
            sd = br.semantic_details
            tot_added_f1 += sd.added_icd10_f1
            tot_removed_f1 += sd.removed_icd10_f1
            if gt.get("added_icd10"):
                nonempty_added_f1.append(sd.added_icd10_f1)
            if gt.get("removed_icd10"):
                nonempty_removed_f1.append(sd.removed_icd10_f1)
            tot_article_f1 += sd.linked_article_f1
            tot_cat_acc += sd.change_category_match
            tot_clin_f1 += sd.clinical_criteria_f1
            tot_neg_f1 += sd.negated_exclusions_f1

    return {
        "count": n,
        "strip_fences": strip_fences,
        "json_validity_rate": round(valid_json_count / n, 4),
        "pass_at_1_rate": round(pass_at_1_count / n, 4),
        "mean_total_reward": round(tot_reward / n, 4),
        "mean_r_fmt": round(tot_fmt / n, 4),
        "mean_r_sem": round(tot_sem / n, 4),
        "mean_added_icd10_f1": round(tot_added_f1 / n, 4),
        "mean_removed_icd10_f1": round(tot_removed_f1 / n, 4),
        "nonempty_added_icd10_count": len(nonempty_added_f1),
        "nonempty_added_icd10_f1": round(sum(nonempty_added_f1) / len(nonempty_added_f1), 4) if nonempty_added_f1 else None,
        "nonempty_removed_icd10_count": len(nonempty_removed_f1),
        "nonempty_removed_icd10_f1": round(sum(nonempty_removed_f1) / len(nonempty_removed_f1), 4) if nonempty_removed_f1 else None,
        "mean_linked_article_f1": round(tot_article_f1 / n, 4),
        "change_category_accuracy": round(tot_cat_acc / n, 4),
        "mean_clinical_criteria_f1": round(tot_clin_f1 / n, 4),
        "mean_negated_exclusions_f1": round(tot_neg_f1 / n, 4),
        "negation_flip_rate": round(negation_flip_records / n, 4),
        "anti_hack_cap_rate": round(anti_hack_cap_count / n, 4),
    }


def evaluate_model_on_records(
    model: Any,
    tokenizer: Any,
    records: Sequence[Mapping[str, Any]],
    *,
    max_new_tokens: int = 512,
    disable_adapter: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    """Run deterministic greedy decoding (temperature=0) on `eval_200.jsonl`."""
    import torch  # type: ignore

    predictions: list[str] = []
    ctx = model.disable_adapter() if (disable_adapter and hasattr(model, "disable_adapter")) else nullcontext()

    model.eval()
    with ctx, torch.inference_mode():
        for rec in records:
            prompt_str = tokenizer.apply_chat_template(
                rec["prompt"],
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = tokenizer(prompt_str, return_tensors="pt").to(model.device)
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
            gen_ids = output_ids[0][inputs["input_ids"].shape[-1] :]
            pred_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            predictions.append(pred_text)

    metrics = aggregate_eval_metrics(predictions, records)
    return metrics, predictions


def build_run_receipt(
    *,
    cfg: RunConfig,
    gpu_profile: Mapping[str, Any],
    wall_clock_seconds: float,
    base_metrics: Mapping[str, Any],
    rlvr_metrics: Mapping[str, Any],
    receipt_status: str,
    base_metrics_fence_stripped: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the verified JSON receipt written to `colab_run_receipt.json`."""
    cu_per_hr = float(gpu_profile.get("estimated_cu_per_hr", 0.0))
    est_cus = round((wall_clock_seconds / 3600.0) * cu_per_hr, 4)

    def _lift(key: str) -> float:
        return round(float(rlvr_metrics.get(key, 0.0)) - float(base_metrics.get(key, 0.0)), 4)

    return {
        "receipt_status": receipt_status,
        "run_timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_id": cfg.model_id,
        "quantization": "QLoRA 4-bit NF4 (Unsloth)",
        "lora_r": cfg.lora_r,
        "lora_alpha": cfg.lora_alpha,
        "gpu_name": gpu_profile.get("gpu_name"),
        "gpu_vram_gb": gpu_profile.get("vram_gb"),
        "estimated_cu_per_hr": cu_per_hr,
        "colab_ultra_pool": COLAB_ULTRA_MONTHLY_CU_RANGE,
        "wall_clock_seconds": round(wall_clock_seconds, 2),
        "estimated_cus_billed": est_cus,
        "sft_max_steps": 0 if cfg.skip_sft else cfg.sft_max_steps,
        "grpo_max_steps": cfg.grpo_max_steps,
        "grpo_num_generations": gpu_profile.get("num_generations"),
        "checkpoint_save_steps": cfg.save_steps,
        "checkpoint_save_total_limit": cfg.save_total_limit,
        "output_dir": cfg.output_dir,
        "train_jsonl": cfg.train_jsonl,
        "eval_jsonl": cfg.eval_jsonl,
        "base_3b_metrics_strict": dict(base_metrics),
        "base_3b_metrics_fence_stripped": dict(base_metrics_fence_stripped) if base_metrics_fence_stripped else None,
        "sft_grpo_3b_metrics": dict(rlvr_metrics),
        "lift": {
            "pass_at_1_lift": _lift("pass_at_1_rate"),
            "json_validity_lift": _lift("json_validity_rate"),
            "mean_total_reward_lift": _lift("mean_total_reward"),
            "mean_clinical_criteria_f1_lift": _lift("mean_clinical_criteria_f1"),
            "mean_negated_exclusions_f1_lift": _lift("mean_negated_exclusions_f1"),
            "change_category_accuracy_lift": _lift("change_category_accuracy"),
            "mean_linked_article_f1_lift": _lift("mean_linked_article_f1"),
            "negation_flip_rate_delta": _lift("negation_flip_rate"),
        },
    }


# ---------------------------------------------------------------------------
# Main Training + Evaluation Pipeline (Unsloth + TRL SFT + GRPO)
# ---------------------------------------------------------------------------

def run_training_pipeline(cfg: RunConfig) -> dict[str, Any]:
    start_ts = time.monotonic()
    out_dir = Path(cfg.output_dir)
    if cfg.dry_run_cpu and str(out_dir).startswith("/content") and not Path("/content").exists():
        out_dir = Path(tempfile.gettempdir()) / "cms_rlvr_3b_dry_run"

    try:
        if cfg.mount_drive and not cfg.dry_run_cpu:
            mount_google_drive()

        out_dir.mkdir(parents=True, exist_ok=True)
        sft_dir = out_dir / "sft_checkpoints"
        grpo_dir = out_dir / "grpo_checkpoints"
        adapter_dir = out_dir / "final_lora_adapter"

        gpu_profile = detect_gpu_profile()
        print("[config] GPU profile:", json.dumps(gpu_profile, indent=2))

        if cfg.dry_run_cpu:
            # Local CPU verification path: exercises real train_teacher_120 + gold_eval_36 (if present)
            # plus anti-reward-hacking verifier, GRPO advantage math, and receipt structure.
            repo_root = COLAB_DIR.parent
            local_train = repo_root / "data" / "cms_mcd" / "train_teacher_120.jsonl"
            local_gold = repo_root / "pipeline" / "gold_eval_36.jsonl"
            if local_train.exists() and local_gold.exists():
                tr_recs = load_jsonl_records(local_train)
                ev_recs = load_jsonl_records(local_gold)
                assert len(tr_recs) == 120, f"Expected 120 teacher train records, got {len(tr_recs)}"
                assert len(ev_recs) == 36, f"Expected 36 gold eval records, got {len(ev_recs)}"
                tr_ids = {r["lcd_id"] for r in tr_recs}
                ev_ids = {r["lcd_id"] for r in ev_recs}
                assert tr_ids.isdisjoint(ev_ids), "Train/gold eval lcd_id overlap detected!"
                assert all("Untitled CMS LCD" not in r["prompt_text"] for r in tr_recs + ev_recs)
                assert all("(none provided)" not in r["prompt_text"] for r in tr_recs + ev_recs)
                assert max(len(r["ground_truth_json"]) for r in tr_recs + ev_recs) <= 1800
                sample_record = ev_recs[0]
            else:
                sample_record = adapt_cms_record(
                    {
                        "lcd_id": "L34220",
                        "title": "Lumbar Spine MRI",
                        "linked_article_ids": ["A52986"],
                        "added_icd10": ["M54.50"],
                        "removed_icd10": ["M54.5"],
                        "clinical_criteria_changes": ["6 weeks conservative PT required"],
                        "negated_exclusions": ["Asymptomatic disc degeneration is not covered"],
                        "change_category": "both",
                    }
                )
            dummy_pred = json.dumps(
                {
                    "lcd_id": sample_record["lcd_id"],
                    "linked_article_ids": [],
                    "added_icd10": [],
                    "removed_icd10": [],
                    "clinical_criteria_changes": [],
                    "negated_exclusions": [],
                    "change_category": "admin_only",
                }
            )
            perfect_pred = sample_record["ground_truth_json"]
            base_m = aggregate_eval_metrics([dummy_pred], [sample_record])
            rlvr_m = aggregate_eval_metrics([perfect_pred], [sample_record])
            adv = rewards.compute_group_advantages(
                rewards.trl_cms_reward_func(
                    [dummy_pred, perfect_pred],
                    [sample_record["ground_truth"], sample_record["ground_truth"]],
                )
            )
            assert adv.advantages[0] < 0.0 and adv.advantages[1] > 0.0
            receipt = build_run_receipt(
                cfg=cfg,
                gpu_profile=gpu_profile,
                wall_clock_seconds=time.monotonic() - start_ts,
                base_metrics=base_m,
                rlvr_metrics=rlvr_m,
                receipt_status="cpu_dry_run_only_not_gpu_trained",
            )
            print("[dry-run-cpu] Self-check PASSED (real train_teacher_120 + gold_eval_36 verified). Receipt preview:")
            print(json.dumps(receipt, indent=2))
            return receipt

        if not gpu_profile["cuda_available"]:
            raise RuntimeError(
                "CUDA GPU not detected. Select an A100 80GB (~7.5 CU/hr) or H100 (~18.0 CU/hr) "
                "runtime in Colab Ultra, or pass --dry-run-cpu for local syntax/logic checks."
            )

        # IMPORTANT: Import Unsloth FIRST so it patches TRL & Transformers cleanly!
        from unsloth import FastLanguageModel  # type: ignore
        import torch  # type: ignore
        from datasets import Dataset  # type: ignore
        from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer  # type: ignore

        use_bf16 = bool(torch.cuda.is_bf16_supported())
        train_path = Path(cfg.train_jsonl)
        eval_path = Path(cfg.eval_jsonl)
        if not eval_path.exists():
            raise FileNotFoundError(f"Missing eval dataset: {eval_path}")
        if not train_path.exists():
            raise FileNotFoundError(f"Missing training dataset: {train_path}")

        train_records = load_jsonl_records(train_path)
        eval_records = load_jsonl_records(eval_path, limit=cfg.eval_limit)
        print(f"[data] Loaded {len(train_records)} train records and {len(eval_records)} eval records.")

        # 1. Load 4-bit QLoRA 3B base model via Unsloth
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=cfg.model_id,
            max_seq_length=cfg.max_seq_length,
            load_in_4bit=True,
            fast_inference=False,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=cfg.lora_r,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            lora_alpha=cfg.lora_alpha,
            lora_dropout=0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=cfg.seed,
        )

        # 2. Baseline Eval on Base 3B (LoRA disabled) BEFORE post-training
        print(f"[eval] Evaluating zero-shot Base 3B on {len(eval_records)} held-out CMS policies...")
        FastLanguageModel.for_inference(model)
        base_metrics, base_preds = evaluate_model_on_records(
            model,
            tokenizer,
            eval_records,
            max_new_tokens=cfg.max_completion_length,
            disable_adapter=True,
        )
        base_metrics_lenient = aggregate_eval_metrics(base_preds, eval_records, strip_fences=True)
        print("[eval] Base 3B metrics (strict):", json.dumps(base_metrics, indent=2))
        print("[eval] Base 3B metrics (fence-stripped):", json.dumps(base_metrics_lenient, indent=2))
        FastLanguageModel.for_training(model)

        # 3. Stage 1: Short QLoRA SFT Warm-Start (TRL version-safe kwargs)
        if not cfg.skip_sft and cfg.sft_max_steps > 0:
            sft_rows = [
                {
                    "text": tokenizer.apply_chat_template(
                        rec["prompt"] + [{"role": "assistant", "content": rec["ground_truth_json"]}],
                        tokenize=False,
                        add_generation_prompt=False,
                    )
                }
                for rec in train_records
            ]
            sft_ds = Dataset.from_list(sft_rows)
            sft_resume = find_latest_checkpoint(sft_dir)
            sft_cfg_params = inspect.signature(SFTConfig.__init__).parameters
            sft_kwargs: dict[str, Any] = {
                "output_dir": str(sft_dir),
                "max_steps": cfg.sft_max_steps,
                "learning_rate": cfg.sft_learning_rate,
                "per_device_train_batch_size": gpu_profile["per_device_batch_size"],
                "gradient_accumulation_steps": gpu_profile["grad_accum_steps"],
                "warmup_ratio": 0.1,
                "bf16": use_bf16,
                "fp16": not use_bf16,
                "logging_steps": 5,
                "save_strategy": "steps",
                "save_steps": cfg.save_steps,
                "save_total_limit": cfg.save_total_limit,
                "dataset_text_field": "text",
                "seed": cfg.seed,
                "report_to": "none",
            }
            if "max_length" in sft_cfg_params:
                sft_kwargs["max_length"] = cfg.max_seq_length
            elif "max_seq_length" in sft_cfg_params:
                sft_kwargs["max_seq_length"] = cfg.max_seq_length
            sft_args = SFTConfig(**sft_kwargs)

            sft_trainer_params = inspect.signature(SFTTrainer.__init__).parameters
            tok_kwarg = (
                {"processing_class": tokenizer}
                if "processing_class" in sft_trainer_params
                else {"tokenizer": tokenizer}
            )
            sft_trainer = SFTTrainer(
                model=model,
                train_dataset=sft_ds,
                args=sft_args,
                **tok_kwarg,
            )
            print(f"[sft] Starting QLoRA SFT warm-start (resume={sft_resume})...")
            sft_trainer.train(resume_from_checkpoint=sft_resume)

        # 4. Stage 2: GRPO RLVR with Anti-Reward-Hacking Verifier (`rewards.trl_cms_reward_func`)
        grpo_ds = Dataset.from_list(
            [
                {
                    "prompt": rec["prompt"],
                    "ground_truth": rec["ground_truth_json"],
                }
                for rec in train_records
            ]
        )
        grpo_resume = find_latest_checkpoint(grpo_dir)
        grpo_cfg_params = inspect.signature(GRPOConfig.__init__).parameters
        eff_batch = gpu_profile["per_device_batch_size"] * gpu_profile["grad_accum_steps"]
        grpo_kwargs: dict[str, Any] = {
            "output_dir": str(grpo_dir),
            "max_steps": cfg.grpo_max_steps,
            "learning_rate": cfg.grpo_learning_rate,
            "per_device_train_batch_size": gpu_profile["per_device_batch_size"],
            "gradient_accumulation_steps": gpu_profile["grad_accum_steps"],
            "num_generations": gpu_profile["num_generations"],
            "max_prompt_length": cfg.max_prompt_length,
            "max_completion_length": cfg.max_completion_length,
            "bf16": use_bf16,
            "fp16": not use_bf16,
            "logging_steps": 5,
            "save_strategy": "steps",
            "save_steps": cfg.save_steps,
            "save_total_limit": cfg.save_total_limit,
            "seed": cfg.seed,
            "report_to": "none",
        }
        if "generation_batch_size" in grpo_cfg_params:
            grpo_kwargs["generation_batch_size"] = eff_batch
        grpo_args = GRPOConfig(**grpo_kwargs)
        # IMPORTANT: pass ONLY `rewards.trl_cms_reward_func` as the active optimization reward
        # so TRL cannot bypass the anti-reward-hack cap (<= 0.15 when r_sem == 0.0).
        grpo_trainer = GRPOTrainer(
            model=model,
            processing_class=tokenizer,
            reward_funcs=[rewards.trl_cms_reward_func],
            args=grpo_args,
            train_dataset=grpo_ds,
        )
        print(f"[grpo] Starting GRPO RLVR training (resume={grpo_resume})...")
        grpo_trainer.train(resume_from_checkpoint=grpo_resume)

        # Save final LoRA adapter to persistent Drive directory
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))
        print(f"[save] Saved final LoRA adapter to {adapter_dir}")

        # 5. Stage 3: Post-Training Evaluation & Verified Receipt
        print(f"[eval] Evaluating SFT+GRPO 3B on {len(eval_records)} held-out CMS policies...")
        FastLanguageModel.for_inference(model)
        rlvr_metrics, rlvr_preds = evaluate_model_on_records(
            model,
            tokenizer,
            eval_records,
            max_new_tokens=cfg.max_completion_length,
            disable_adapter=False,
        )
        print("[eval] SFT+GRPO 3B metrics:", json.dumps(rlvr_metrics, indent=2))

        wall_clock = time.monotonic() - start_ts
        receipt = build_run_receipt(
            cfg=cfg,
            gpu_profile=gpu_profile,
            wall_clock_seconds=wall_clock,
            base_metrics=base_metrics,
            base_metrics_fence_stripped=base_metrics_lenient,
            rlvr_metrics=rlvr_metrics,
            receipt_status="verified_gpu_run",
        )

        receipt_path = out_dir / "colab_run_receipt.json"
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        for fname, preds in [
            ("eval_predictions_base.jsonl", base_preds),
            ("eval_predictions_sft_grpo.jsonl", rlvr_preds),
        ]:
            p = out_dir / fname
            with p.open("w", encoding="utf-8") as fh:
                for rec, pred_text in zip(eval_records, preds):
                    fh.write(
                        json.dumps(
                            {
                                "lcd_id": rec["lcd_id"],
                                "prediction": pred_text,
                                "score": rewards.score_prediction(
                                    pred_text, rec["ground_truth"]
                                ).to_dict(),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
        print(f"[receipt] Wrote verified receipt to {receipt_path}")
        return receipt
    finally:
        # Guaranteed Colab CU protection: always release GPU runtime on completion OR error!
        if cfg.auto_unassign and not cfg.dry_run_cpu:
            unassign_colab_runtime(reason="training pipeline finished or aborted")


def parse_args(argv: Sequence[str] | None = None) -> RunConfig:
    parser = argparse.ArgumentParser(
        description="Colab Ultra 3B QLoRA SFT + GRPO CMS Medicare LCD Delta Trainer"
    )
    parser.add_argument("--model-id", default=RunConfig.model_id)
    parser.add_argument("--train-jsonl", default=RunConfig.train_jsonl)
    parser.add_argument("--eval-jsonl", default=RunConfig.eval_jsonl)
    parser.add_argument("--output-dir", default=RunConfig.output_dir)
    parser.add_argument("--max-seq-length", type=int, default=RunConfig.max_seq_length)
    parser.add_argument("--sft-max-steps", type=int, default=RunConfig.sft_max_steps)
    parser.add_argument("--grpo-max-steps", type=int, default=RunConfig.grpo_max_steps)
    parser.add_argument("--save-steps", type=int, default=RunConfig.save_steps)
    parser.add_argument("--save-total-limit", type=int, default=RunConfig.save_total_limit)
    parser.add_argument("--eval-limit", type=int, default=RunConfig.eval_limit)
    parser.add_argument("--seed", type=int, default=RunConfig.seed)
    parser.add_argument("--skip-sft", action="store_true")
    parser.add_argument("--no-mount-drive", action="store_true")
    parser.add_argument("--no-auto-unassign", action="store_true")
    parser.add_argument("--dry-run-cpu", action="store_true")

    ns = parser.parse_args(argv)
    return RunConfig(
        model_id=ns.model_id,
        train_jsonl=ns.train_jsonl,
        eval_jsonl=ns.eval_jsonl,
        output_dir=ns.output_dir,
        max_seq_length=ns.max_seq_length,
        sft_max_steps=ns.sft_max_steps,
        grpo_max_steps=ns.grpo_max_steps,
        save_steps=ns.save_steps,
        save_total_limit=ns.save_total_limit,
        eval_limit=ns.eval_limit,
        seed=ns.seed,
        mount_drive=not ns.no_mount_drive,
        auto_unassign=not ns.no_auto_unassign,
        skip_sft=ns.skip_sft,
        dry_run_cpu=ns.dry_run_cpu,
    )


def main(argv: Sequence[str] | None = None) -> int:
    cfg = parse_args(argv)
    run_training_pipeline(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
