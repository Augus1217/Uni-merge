#!/usr/bin/env python3
"""Gate 2 (Local) & Gate 3: CPU-only checkpoint structure, template diff, ΔW norm
(Full BF16 & PEFT LoRA), special-token embedding drift, pairwise cosine similarity,
and architecture- & norm-aware automatic solver routing.

Usage:
  python3 audit_local_weights.py \
      --base /models/base \
      --expert llm:qwopus36=/models/qwopus36 \
      --expert mllm:zwz2=/models/zwz2 \
      --expert lora:termgrade=/models/termgrade_lora \
      --trust-cap 0.35 --sample-layers 24 \
      --out-json /tmp/audit_weights.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path
from typing import Any

np: Any = None

VISUAL_PREFIXES = (
    "model.visual.",
    "visual.",
    "vision_tower.",
    "model.vision_tower.",
    "multi_modal_projector.",
    "model.multi_modal_projector.",
    "embed_vision.",
    "model.embed_vision.",
)
SPECIAL_THINK_STOP_CANDIDATES = (
    "<think>",
    "</think>",
    "<|channel>",
    "<channel|>",
    "<|thought|>",
    "<thought|>",
    "<|turn>",
    "<turn|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<eos>",
    "<end_of_turn>",
    "</s>",
)


def is_mtp_key(key: str) -> bool:
    return key.startswith("mtp.") or ".mtp." in key


def _ensure_numpy():
    global np
    if np is None:
        try:
            import numpy as _np
            np = _np
        except ImportError as exc:
            raise SystemExit(f"numpy is required (pip install numpy): {exc}")
    return np


def _import_safetensors():
    try:
        from safetensors import safe_open
        return safe_open
    except ImportError as exc:
        raise SystemExit(f"safetensors is required (pip install safetensors): {exc}")


def resolve_ckpt_dir(path: Path) -> Path:
    """Resolve checkpoint root if nested inside a single subdir (e.g. ::BF16)."""
    if (path / "config.json").is_file() or (path / "adapter_config.json").is_file():
        return path
    for marker in ("config.json", "adapter_config.json"):
        cands = sorted(p.parent for p in path.rglob(marker))
        if len(cands) == 1:
            return cands[0]
    return path


def load_weight_map(model_dir: Path, base_keys: set[str] | None = None) -> dict[str, tuple[Path, str]]:
    """Return {canonical_key: (shard_path, raw_key)}, normalizing optional missing 'model.' prefix."""
    idx = model_dir / "model.safetensors.index.json"
    if idx.is_file():
        wm = json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
        raw = {k: model_dir / v for k, v in wm.items()}
    else:
        single = model_dir / "model.safetensors"
        if not single.is_file():
            raise FileNotFoundError(f"No model.safetensors[.index.json] found in {model_dir}")
        safe_open = _import_safetensors()
        with safe_open(str(single), framework="pt", device="cpu") as f:
            raw = {k: single for k in f.keys()}

    if base_keys is None:
        return {k: (p, k) for k, p in raw.items()}

    direct_hits = len(set(raw) & base_keys)
    prefixed_hits = len({f"model.{k}" for k in raw} & base_keys)
    if prefixed_hits > direct_hits and prefixed_hits >= int(0.8 * len(base_keys)):
        return {(f"model.{k}" if f"model.{k}" in base_keys else k): (p, k) for k, p in raw.items()}
    return {k: (p, k) for k, p in raw.items()}


def load_tensor_f32(shard_path: Path, key: str):
    _ensure_numpy()
    safe_open = _import_safetensors()
    try:
        import torch
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            t = f.get_tensor(key)
            return t.detach().to(torch.float32).numpy()
    except ImportError:
        with safe_open(str(shard_path), framework="numpy") as f:
            return f.get_tensor(key).astype(np.float32, copy=False)


def read_json_if(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def infer_base_profile(base_cfg: dict[str, Any]) -> dict[str, Any]:
    """Infer architecture regime (Dense vs Sparse-MoE) and approximate scale tier from config.json."""
    text_cfg = base_cfg.get("text_config") if isinstance(base_cfg.get("text_config"), dict) else base_cfg
    hidden = int(text_cfg.get("hidden_size") or 0)
    inter = int(text_cfg.get("intermediate_size") or 0)
    layers = int(text_cfg.get("num_hidden_layers") or 0)
    num_experts = int(text_cfg.get("num_experts") or text_cfg.get("num_local_experts") or 0)
    is_moe = num_experts >= 8
    if is_moe:
        scale_tier = "100B+_moe" if num_experts >= 256 and hidden >= 3072 else "35B_moe"
    elif hidden <= 2048 and layers <= 32:
        scale_tier = "0.8B-2B_dense"
    elif hidden <= 4096 and layers <= 48:
        scale_tier = "4B-12B_dense"
    else:
        scale_tier = "27B-35B_dense"
    return {
        "is_moe": is_moe,
        "num_experts": num_experts,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": layers,
        "scale_tier": scale_tier,
        "has_vision": "vision_config" in base_cfg,
        "wide_layer_cpu_guard": (not is_moe) and (inter >= 16384 or hidden >= 4096),
    }


def chat_template_hash(model_dir: Path) -> str:
    jinja = model_dir / "chat_template.jinja"
    if jinja.is_file():
        return hashlib.sha256(jinja.read_bytes()).hexdigest()[:12]
    tcfg = read_json_if(model_dir / "tokenizer_config.json")
    tmpl = tcfg.get("chat_template")
    if tmpl:
        return hashlib.sha256(str(tmpl).encode("utf-8")).hexdigest()[:12]
    return "none"


def resolve_special_token_ids(base_dir: Path) -> dict[str, int]:
    tok_map: dict[str, int] = {}
    tcfg = read_json_if(base_dir / "tokenizer_config.json")
    for tid_str, meta in (tcfg.get("added_tokens_decoder") or {}).items():
        if isinstance(meta, dict) and meta.get("content") in SPECIAL_THINK_STOP_CANDIDATES:
            tok_map[meta["content"]] = int(tid_str)

    tok_json = read_json_if(base_dir / "tokenizer.json")
    for item in tok_json.get("added_tokens") or []:
        if isinstance(item, dict) and item.get("content") in SPECIAL_THINK_STOP_CANDIDATES:
            tok_map[item["content"]] = int(item["id"])

    eos = read_json_if(base_dir / "generation_config.json").get("eos_token_id")
    if isinstance(eos, int):
        tok_map[f"eos:{eos}"] = eos
    elif isinstance(eos, list):
        for i, tid in enumerate(eos):
            if isinstance(tid, int):
                tok_map[f"eos[{i}]:{tid}"] = tid
    return tok_map


def select_audit_keys(common_keys: list[str], sample_layers: int, all_tensors: bool) -> tuple[list[str], list[str], list[str]]:
    embed_keys = [k for k in common_keys if k.endswith("embed_tokens.weight") or k == "lm_head.weight"]
    vis_all = [k for k in common_keys if k.startswith(VISUAL_PREFIXES) and k.endswith(".weight")]
    lm_all = [
        k for k in common_keys
        if not k.startswith(VISUAL_PREFIXES)
        and not is_mtp_key(k)
        and k not in embed_keys
        and k.endswith(".weight")
        and ("proj.weight" in k or "mlp." in k or "self_attn." in k or "linear_attn." in k)
    ]
    if all_tensors:
        return lm_all, vis_all, embed_keys

    def pick_evenly(seq: list[str], n: int) -> list[str]:
        if len(seq) <= n or n <= 0:
            return seq
        idxs = sorted({int(round(i * (len(seq) - 1) / (n - 1))) for i in range(n)})
        return [seq[i] for i in idxs]

    return pick_evenly(lm_all, max(8, sample_layers * 3)), pick_evenly(vis_all, 12), embed_keys


def audit_lora_expert(base_map: dict[str, tuple[Path, str]], lora_dir: Path, kind: str, trust_cap: float) -> dict[str, Any]:
    """Audit a PEFT LoRA checkpoint directly against Base weights on CPU."""
    _ensure_numpy()
    acfg = read_json_if(lora_dir / "adapter_config.json")
    r = float(acfg.get("r", 1) or 1)
    alpha = float(acfg.get("lora_alpha", r) or r)
    scale = alpha / max(r, 1.0)
    st_path = lora_dir / "adapter_model.safetensors"
    if not st_path.is_file():
        return {"kind": kind, "path": str(lora_dir), "arch_status": "FAIL_NO_ADAPTER_WEIGHTS", "verdict": "REJECT", "flags": ["NO_ADAPTER_WEIGHTS"]}

    safe_open = _import_safetensors()
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        keys = list(f.keys())

    vis_keys = [k for k in keys if any(v in k for v in ("vision_tower", "visual", "embed_vision", "multi_modal_projector"))]
    lm_keys_all = [k for k in keys if k not in vis_keys]
    a_keys = [k for k in keys if ".lora_A." in k]
    step = max(1, len(a_keys) // 60)

    ratios: list[float] = []
    max_r, max_layer = 0.0, ""
    nan_inf = 0
    for ak in a_keys[::step]:
        bk = ak.replace(".lora_A.", ".lora_B.")
        if bk not in keys:
            continue
        A = load_tensor_f32(st_path, ak)
        B = load_tensor_f32(st_path, bk)
        if not (np.isfinite(A).all() and np.isfinite(B).all()):
            nan_inf += 1
            continue
        delta = (B @ A) * scale
        base_k = ak.replace("base_model.model.", "").replace(".lora_A.default.weight", ".weight").replace(".lora_A.weight", ".weight")
        if base_k not in base_map and f"model.{base_k}" in base_map:
            base_k = f"model.{base_k}"
        if base_k not in base_map:
            continue
        b_shard, b_raw = base_map[base_k]
        W = load_tensor_f32(b_shard, b_raw)
        if W.shape != delta.shape:
            continue
        ratio = float(np.linalg.norm(delta) / max(float(np.linalg.norm(W)), 1e-12))
        ratios.append(ratio)
        if ratio > max_r:
            max_r, max_layer = ratio, base_k

    flags: list[str] = []
    verdict = "PASS"
    if len(lm_keys_all) == 0 and len(vis_keys) > 0:
        arch_status = f"FAIL_LORA_VISION_ONLY(r={int(r)},vis={len(vis_keys)},lm=0)"
        flags.append(arch_status)
        verdict = "REJECT"
    else:
        arch_status = f"LORA_OK(r={int(r)},lm={len(lm_keys_all)},vis={len(vis_keys)})"
        if r <= 4:
            flags.append(f"LOW_RANK_LORA(r={int(r)})")
    if nan_inf > 0:
        flags.append(f"NAN_INF({nan_inf})")
        verdict = "REJECT"
    if ratios and max_r < 1e-5:
        flags.append("CLONE_ZERO_DELTA")
        verdict = "REJECT"
    elif max_r > 0.60:
        flags.append(f"OUTLIER_NORM({max_r:.3f})")
        verdict = "QUARANTINE"
    elif max_r > trust_cap and verdict == "PASS":
        flags.append(f"EXCEEDS_TRUST_CAP({max_r:.3f}>{trust_cap})")
        verdict = "WARN"

    med_r = float(statistics.median(ratios)) if ratios else 0.0
    p95_r = float(np.percentile(ratios, 95)) if ratios else 0.0
    return {
        "kind": kind,
        "path": str(lora_dir),
        "arch_status": arch_status,
        "chat_template_diff": False,
        "eos_diff": False,
        "lm_median_r": round(med_r, 6),
        "lm_p95_r": round(p95_r, 6),
        "lm_max_r": round(max_r, 6),
        "lm_max_layer": max_layer,
        "vis_max_r": 0.0,
        "embed_r": {},
        "special_tok_drift_ratio": 0.0,
        "special_tok_drift_worst": "",
        "nan_inf": nan_inf,
        "shape_mismatch": 0,
        "flags": flags,
        "verdict": verdict,
    }


def parse_expert_spec(spec: str) -> tuple[str, str, Path]:
    """Accept '[llm:|mllm:|lora:]name=/path[::subdir]'."""
    if "=" not in spec:
        raise argparse.ArgumentTypeError(f"Expected [kind:]name=/path, got {spec}")
    lhs, rhs = spec.split("=", 1)
    kind, name = lhs.split(":", 1) if ":" in lhs else ("auto", lhs)
    if "::" in rhs:
        root_s, sub_s = rhs.split("::", 1)
        path = (Path(root_s.strip()) / sub_s.strip()).resolve()
    else:
        path = resolve_ckpt_dir(Path(rhs.strip()).resolve())
    return kind.strip().lower(), name.strip(), path


def recommend_solver(
    experts_report: dict[str, Any],
    trust_cap: float,
    base_profile: dict[str, Any] | None = None,
    pair_flags: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Route to the optimal Uni-merge solver using architecture, scale, delta norms, and cosine conflicts."""
    prof = base_profile or {"is_moe": False, "scale_tier": "27B-35B_dense", "has_vision": True}
    meds = [e["lm_median_r"] for e in experts_report.values() if e.get("lm_median_r") and e["lm_median_r"] > 1e-6]
    maxes = [e["lm_max_r"] for e in experts_report.values() if e.get("lm_max_r") is not None]
    peak_r = max(maxes) if maxes else 0.0
    spread = (max(meds) / min(meds)) if len(meds) >= 2 and min(meds) > 0 else 1.0
    k = len(experts_report)
    has_conflict = any(pf.get("tag") == "CONFLICT_PAIR" for pf in (pair_flags or []))
    scale_tier = prof.get("scale_tier", "27B-35B_dense")

    if peak_r > 0.60 or spread > 100.0:
        tier = "OUTLIER_QUARANTINE"
        primary = "quarantine_then_tr_calibflow"
        cli = "--baseline calibflow --calibflow-init-mode zero --calibflow-trust-cap 0.35 --lambda-gen 1.0"
        rec = f"Outlier delta detected (peak_r={peak_r:.3f}, spread={spread:.1f}x). Quarantine outlier expert(s) first, then merge with TR-CalibFlow or InvSpec."
    elif prof.get("is_moe"):
        tier = "SPARSE_MOE"
        primary = "pythafold"
        cli = "--baseline pythafold --parameter-scope qwen4-moe --general-data <anchor.jsonl> --general-samples 72"
        rec = (
            f"Sparse-MoE backbone ({scale_tier}, E={prof.get('num_experts')}). "
            "Prefer PythaFold (0-GB Gram, unlocks MoE Top-K routers) or TR-CalibFlow-MoE "
            "(--baseline calibflow --calibflow-trust-cap 0.025 --lambda-gen 1.0 --calibflow-moe-lambda-ratio 1.0)."
        )
    elif scale_tier == "0.8B-2B_dense" and (k >= 12 or has_conflict):
        tier = "COMPACT_HIGH_CONFLICT"
        primary = "modulefit"
        cli = "--baseline modulefit --parameter-scope with-vision"
        rec = f"Compact dense model ({scale_tier}, K={k}, conflict={has_conflict}). Prefer ModuleFit hierarchical fitting (or anchored CalibFlow)."
    elif scale_tier == "4B-12B_dense":
        tier = "MID_DENSE"
        primary = "invspec"
        cli = "--baseline invspec --lambda-gen 1.0 --general-data <anchor.jsonl> --cads-visual-policy exclude_text_only"
        rec = f"Mid-scale dense/VLM ({scale_tier}, peak_r={peak_r:.3f}, spread={spread:.1f}x). Prefer InvSpec (best Pareto, 23-35x faster than eigh)."
    elif peak_r > trust_cap or spread > 10.0 or has_conflict:
        tier = "HETEROGENEOUS_DENSE"
        primary = "tr_calibflow"
        cli = f"--baseline calibflow --calibflow-init-mode zero --calibflow-trust-cap {trust_cap} --lambda-gen 1.0 --cads-visual-policy exclude_text_only"
        rec = (
            f"Heterogeneous/conflicting deltas (peak_r={peak_r:.3f}, spread={spread:.1f}x, conflict={has_conflict}). "
            f"Use TR-CalibFlow (--calibflow-trust-cap {trust_cap}) + InvSpec (reusing container-local /tmp Gram cache); avoid unanchored WUDI/Mean."
        )
    else:
        tier = "CLEAN_LARGE_DENSE"
        primary = "tr_calibflow_and_invspec"
        cli = f"--baseline calibflow --calibflow-init-mode zero --calibflow-trust-cap {trust_cap} --lambda-gen 1.0 --cads-visual-policy exclude_text_only"
        rec = (
            f"Clean large dense pool ({scale_tier}, peak_r={peak_r:.3f} < {trust_cap}, spread={spread:.1f}x). "
            "Standardize on TR-CalibFlow (exact safe superset of plain CalibFlow; skip plain CalibFlow!) "
            "+ InvSpec (reuse container-local /tmp Gram cache, ~8 min) + PythaFold (0-GB Gram) + WUDI baseline."
        )
    wide_note = (
        " [Wide-layer guard: intermediate_size>=16384 detected; ensure invspec routes d>=16384 Cholesky/flow to CPU FP64 and unset PYTORCH_CUDA_ALLOC_CONF.]"
        if prof.get("wide_layer_cpu_guard")
        else ""
    )
    return {
        "K": k,
        "scale_tier": scale_tier,
        "is_moe": bool(prof.get("is_moe")),
        "wide_layer_cpu_guard": bool(prof.get("wide_layer_cpu_guard")),
        "peak_r": round(peak_r, 5),
        "energy_spread": round(spread, 2),
        "tier": tier,
        "primary_solver": primary,
        "recommended_flags": cli,
        "recommendation": rec + wide_note,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Gate 2 (Local) & Gate 3: Weight-Delta Norm, Template Diff & Solver Router")
    ap.add_argument("--base", type=Path, required=True, help="Local Base checkpoint directory")
    ap.add_argument("--expert", action="append", required=True, help="[llm:|mllm:|lora:]name=/path[::subdir] (repeatable)")
    ap.add_argument("--trust-cap", type=float, default=0.35, help="TR-CalibFlow trust cap threshold (default: 0.35)")
    ap.add_argument("--sample-layers", type=int, default=24, help="Number of LM layer groups to sample (default: 24)")
    ap.add_argument("--all-tensors", action="store_true", help="Audit EVERY weight tensor (slower, exhaustive)")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()
    _ensure_numpy()

    base_dir = resolve_ckpt_dir(args.base.resolve())
    base_cfg = read_json_if(base_dir / "config.json")
    base_profile = infer_base_profile(base_cfg)
    base_map = load_weight_map(base_dir)
    base_non_mtp = {k for k in base_map if not is_mtp_key(k)}
    base_tmpl_sha = chat_template_hash(base_dir)
    base_gen_eos = read_json_if(base_dir / "generation_config.json").get("eos_token_id")
    special_tids = resolve_special_token_ids(base_dir)

    specs = [parse_expert_spec(s) for s in args.expert]
    full_specs = []
    lora_specs = []
    for kind, name, edir in specs:
        if kind == "lora" or ((edir / "adapter_config.json").is_file() and not (edir / "model.safetensors.index.json").is_file() and not (edir / "model.safetensors").is_file()):
            lora_specs.append(("lora", name, edir))
        else:
            full_specs.append((kind, name, edir))

    all_common = set(base_non_mtp)
    exp_maps: dict[str, dict[str, tuple[Path, str]]] = {}
    for _, name, edir in full_specs:
        em = load_weight_map(edir, base_keys=base_non_mtp)
        exp_maps[name] = em
        all_common &= {k for k in em if not is_mtp_key(k)}

    lm_keys, vis_keys, embed_keys = select_audit_keys(sorted(all_common), args.sample_layers, args.all_tensors)
    cos_keys = lm_keys[: min(16, len(lm_keys))]

    base_cache: dict[str, tuple[Any, float]] = {}
    if full_specs:
        print(f"[G2/G3] Caching {len(lm_keys)} LM + {len(vis_keys)} visual + {len(embed_keys)} embed Base tensors...", file=sys.stderr)
        for k in lm_keys + vis_keys + embed_keys:
            shard_p, raw_k = base_map[k]
            arr = load_tensor_f32(shard_p, raw_k)
            base_cache[k] = (arr, float(np.linalg.norm(arr)))

    rng = np.random.default_rng(2026)
    sketch_idx = {}
    for k in cos_keys:
        if k in base_cache:
            n = base_cache[k][0].size
            m = min(n, 4096)
            sketch_idx[k] = rng.choice(n, size=m, replace=False) if n > m else np.arange(n)

    sketches: dict[str, Any] = {}
    experts_out: dict[str, Any] = {}
    any_fail = False

    for kind, name, edir in full_specs:
        print(f"[G2/G3] Auditing {name} ({kind}) @ {edir}", file=sys.stderr)
        em = exp_maps[name]
        exp_non_mtp = {k for k in em if not is_mtp_key(k)}
        miss = sorted(base_non_mtp - exp_non_mtp)
        extra = sorted(exp_non_mtp - base_non_mtp)

        flags: list[str] = []
        verdict = "PASS"
        if not miss and not extra:
            arch_status = "EXACT"
        elif not miss and extra == ["lm_head.weight"]:
            arch_status = "EXACT(+untied_lm_head)"
            flags.append("UNTIED_LM_HEAD")
        elif not extra and miss and all(k.startswith(VISUAL_PREFIXES) for k in miss):
            arch_status = f"GRAFT_VISUAL_OK(miss_vis={len(miss)})"
            flags.append(arch_status)
        else:
            arch_status = f"FAIL_KEYS(miss={len(miss)},extra={len(extra)})"
            flags.append(arch_status)
            verdict = "REJECT"

        tmpl_sha = chat_template_hash(edir)
        exp_eos = read_json_if(edir / "generation_config.json").get("eos_token_id")
        tmpl_diff = tmpl_sha != "none" and base_tmpl_sha != "none" and tmpl_sha != base_tmpl_sha
        eos_diff = exp_eos is not None and base_gen_eos is not None and exp_eos != base_gen_eos
        if tmpl_diff:
            flags.append("CHAT_TEMPLATE_DIFF")
        if eos_diff:
            flags.append(f"EOS_DIFF({exp_eos}!={base_gen_eos})")

        lm_ratios: list[float] = []
        max_r, max_layer = 0.0, ""
        nan_inf = 0
        shape_mismatch = 0
        sketch_parts = []

        for k in lm_keys:
            if k not in em:
                continue
            b_arr, b_norm = base_cache[k]
            shard_p, raw_k = em[k]
            e_arr = load_tensor_f32(shard_p, raw_k)
            if e_arr.shape != b_arr.shape:
                shape_mismatch += 1
                continue
            if not np.isfinite(e_arr).all():
                nan_inf += 1
                continue
            diff = e_arr - b_arr
            r = float(np.linalg.norm(diff)) / max(b_norm, 1e-12)
            lm_ratios.append(r)
            if r > max_r:
                max_r, max_layer = r, k
            if k in sketch_idx:
                sketch_parts.append(diff.reshape(-1)[sketch_idx[k]])

        vis_max_r = 0.0
        for k in vis_keys:
            if k not in em:
                continue
            b_arr, b_norm = base_cache[k]
            shard_p, raw_k = em[k]
            e_arr = load_tensor_f32(shard_p, raw_k)
            if e_arr.shape != b_arr.shape or not np.isfinite(e_arr).all():
                continue
            vis_max_r = max(vis_max_r, float(np.linalg.norm(e_arr - b_arr)) / max(b_norm, 1e-12))

        embed_r: dict[str, float] = {}
        special_drift_max_ratio = 0.0
        special_drift_worst_tok = ""
        for k in embed_keys:
            if k not in em:
                continue
            b_arr, b_norm = base_cache[k]
            shard_p, raw_k = em[k]
            e_arr = load_tensor_f32(shard_p, raw_k)
            if e_arr.shape != b_arr.shape or not np.isfinite(e_arr).all():
                shape_mismatch += int(e_arr.shape != b_arr.shape)
                continue
            diff = e_arr - b_arr
            embed_r[k] = round(float(np.linalg.norm(diff)) / max(b_norm, 1e-12), 6)
            if diff.ndim == 2 and special_tids:
                row_norms = np.linalg.norm(diff, axis=1)
                med_row = float(np.median(row_norms))
                if med_row > 1e-9:
                    for tok_name, tid in special_tids.items():
                        if 0 <= tid < diff.shape[0]:
                            ratio = float(row_norms[tid]) / med_row
                            if ratio > special_drift_max_ratio:
                                special_drift_max_ratio = ratio
                                special_drift_worst_tok = f"{tok_name}@{k}"

        med_r = float(statistics.median(lm_ratios)) if lm_ratios else 0.0
        p95_r = float(np.percentile(lm_ratios, 95)) if lm_ratios else 0.0

        if nan_inf > 0:
            flags.append(f"NAN_INF({nan_inf})")
            verdict = "REJECT"
        if shape_mismatch > 0:
            flags.append(f"SHAPE_MISMATCH({shape_mismatch})")
            verdict = "REJECT"
        if max_r < 1e-5:
            flags.append("CLONE_ZERO_DELTA")
            verdict = "REJECT"
        elif max_r > 0.60:
            flags.append(f"OUTLIER_NORM({max_r:.3f})")
            verdict = "QUARANTINE"
        elif max_r > args.trust_cap:
            flags.append(f"EXCEEDS_TRUST_CAP({max_r:.3f}>{args.trust_cap})")
            if verdict == "PASS":
                verdict = "WARN"
        if kind == "llm" and vis_max_r > 1e-5:
            flags.append(f"LLM_VISION_MUTATED({vis_max_r:.4f})")
            if verdict == "PASS":
                verdict = "WARN"
        if special_drift_max_ratio > 8.0:
            flags.append(f"SPECIAL_TOK_DRIFT({special_drift_max_ratio:.1f}x:{special_drift_worst_tok})")
            if verdict == "PASS":
                verdict = "WARN"
        elif special_drift_max_ratio > 3.0:
            flags.append(f"TOK_DRIFT_HIGH_RISK({special_drift_max_ratio:.1f}x:{special_drift_worst_tok})")
            if verdict == "PASS":
                verdict = "WARN"
        needs_strict_gate4 = bool(tmpl_diff or eos_diff or special_drift_max_ratio > 3.0)
        if needs_strict_gate4:
            flags.append("HIGH_RISK_FORMAT_DRIFT(strict_G4)")

        if verdict in ("REJECT", "QUARANTINE"):
            any_fail = True
        if sketch_parts:
            sketches[name] = np.concatenate(sketch_parts)

        experts_out[name] = {
            "kind": kind,
            "path": str(edir),
            "arch_status": arch_status,
            "chat_template_diff": tmpl_diff,
            "eos_diff": eos_diff,
            "lm_median_r": round(med_r, 6),
            "lm_p95_r": round(p95_r, 6),
            "lm_max_r": round(max_r, 6),
            "lm_max_layer": max_layer,
            "vis_max_r": round(vis_max_r, 6),
            "embed_r": embed_r,
            "special_tok_drift_ratio": round(special_drift_max_ratio, 2),
            "special_tok_drift_worst": special_drift_worst_tok,
            "needs_strict_gate4": needs_strict_gate4,
            "nan_inf": nan_inf,
            "shape_mismatch": shape_mismatch,
            "flags": flags,
            "verdict": verdict,
        }

    for kind, name, edir in lora_specs:
        print(f"[G2/G3] Auditing PEFT LoRA {name} @ {edir}", file=sys.stderr)
        rec = audit_lora_expert(base_map, edir, kind, args.trust_cap)
        experts_out[name] = rec
        if rec["verdict"] in ("REJECT", "QUARANTINE"):
            any_fail = True

    names = list(sketches.keys())
    pair_flags: list[dict[str, Any]] = []
    for i in range(len(names)):
        vi = sketches[names[i]]
        ni = float(np.linalg.norm(vi))
        for j in range(i + 1, len(names)):
            vj = sketches[names[j]]
            nj = float(np.linalg.norm(vj))
            if ni > 1e-12 and nj > 1e-12 and vi.shape == vj.shape:
                cos = float(np.dot(vi, vj) / (ni * nj))
                if cos > 0.85:
                    pair_flags.append({"pair": [names[i], names[j]], "cos": round(cos, 4), "tag": "REDUNDANT_PAIR"})
                elif cos < -0.15:
                    pair_flags.append({"pair": [names[i], names[j]], "cos": round(cos, 4), "tag": "CONFLICT_PAIR"})

    routing = recommend_solver(experts_out, args.trust_cap, base_profile=base_profile, pair_flags=pair_flags)
    report = {
        "base": str(base_dir),
        "base_profile": base_profile,
        "trust_cap": args.trust_cap,
        "routing": routing,
        "experts": experts_out,
        "pair_flags": pair_flags,
    }

    print("| Expert | Kind | Arch | Tmpl/EOS | Med `‖ΔW‖/‖W‖` | Max `‖ΔW‖/‖W‖` | Vis Max | Tok Drift | Verdict | Flags |")
    print("| :--- | :---: | :--- | :---: | ---: | ---: | ---: | ---: | :---: | :--- |")
    for name, e in experts_out.items():
        te = ("T" if e["chat_template_diff"] else "-") + "/" + ("E" if e["eos_diff"] else "-")
        print(
            f"| `{name}` | {e['kind']} | {e['arch_status']} | {te} | "
            f"{e['lm_median_r']:.4f} | {e['lm_max_r']:.4f} | {e['vis_max_r']:.4f} | "
            f"{e['special_tok_drift_ratio']:.1f}x | **{e['verdict']}** | {', '.join(e['flags']) or 'clean'} |"
        )
    print(f"\n**Solver Routing ({routing['tier']} -> `{routing['primary_solver']}`)**: {routing['recommendation']}")
    print(f"**Recommended CLI**: `python scripts/merge.py {routing['recommended_flags']}`")
    if pair_flags:
        print("\n**Pairwise Delta Flags**:")
        for pf in pair_flags:
            print(f"- `{pf['pair'][0]}` vs `{pf['pair'][1]}`: cos={pf['cos']} ({pf['tag']})")

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\n[SAVED] {args.out_json}", file=sys.stderr)
    return 2 if any_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
