#!/usr/bin/env python3
"""Gate 1 & Remote Gate 2: Zero-download Hugging Face pre-merge expert auditor.

Checks every candidate expert (Full BF16 or PEFT LoRA, including nested subdirs like
`name=org/repo::BF16`) BEFORE downloading:
  - Gate 1: gated status, license tier, quantization traps (GGUF/AWQ/FP8/GPTQ/EXL2/BNB/MLX),
            abliteration/uncensored traps, base lineage metadata.
  - Gate 2: config.json architecture diff vs Base, exact safetensors key-set diff vs Base
            (EXACT, EXACT(prefix_norm), EXACT(+untied_lm_head), GRAFT_VISUAL_OK, FAIL_ARCH),
            PEFT LoRA target inspection (catches vision-only mis-targeted LoRAs!),
            and tokenizer_config / chat_template / eos_token_id diff.

Usage:
  python3 audit_remote_hf.py \
      --base Qwen/Qwen3.6-27B \
      --expert qwopus36=Jackrong/Qwopus3.6-27B-v2 \
      --expert tmax_v11=TMaxxx/tmax-27b-v1.1 \
      --out-json /tmp/audit_remote.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

PERMISSIVE_LIC = {"apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause", "cc0-1.0", "isc", "unlicense"}
ATTRIBUTION_LIC = {"cc-by-4.0", "cc-by-3.0", "cc-by-sa-4.0", "cc-by-sa-3.0"}
RESTRICTED_LIC_KEYS = ("openrail", "ocria", "non-commercial", "nc", "gpl", "llama", "qwen-research", "gemma", "other")

QUANT_RE = re.compile(
    r"(?:^|[-_./])(gguf|awq|gptq|fp8|exl2|exl3|bnb|bitsandbytes|4bit|8bit|int4|int8|mlx|hqq|aqlm|nvfp4|mxfp4)(?:$|[-_./])",
    re.I,
)
ABLIT_RE = re.compile(
    r"(abliterat|uncensor|heretic|obliterat|lorablat|refusal[-_ ]?remov|jailbreak|unaligned|amoral)",
    re.I,
)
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
PRETRAIN_BASE_RE = re.compile(r"(?:^|[-_/])(base|pt|pretrain|pretrained)$", re.I)


def is_mtp_key(key: str) -> bool:
    return key.startswith("mtp.") or ".mtp." in key


def is_pretrain_base_name(repo_id: str | None) -> bool:
    if not repo_id:
        return False
    tail = str(repo_id).strip().rstrip("/").split("/")[-1]
    return bool(PRETRAIN_BASE_RE.search(tail))


def _headers(token: str | None) -> dict[str, str]:
    h = {"User-Agent": "UniMerge-PreMergeAudit/2.0"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def http_get_bytes(url: str, token: str | None = None, timeout: int = 20, extra_headers: dict[str, str] | None = None) -> tuple[int, bytes]:
    hdrs = _headers(token)
    if extra_headers:
        hdrs.update(extra_headers)
    req = urllib.request.Request(url, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, b""
    except Exception:
        return 0, b""


def http_get_json(url: str, token: str | None = None, timeout: int = 20) -> tuple[int, Any]:
    code, body = http_get_bytes(url, token=token, timeout=timeout)
    if code != 200 or not body:
        return code, None
    try:
        return code, json.loads(body.decode("utf-8"))
    except Exception:
        return code, None


def _file_url(endpoint: str, repo: str, rel_path: str, subdir: str = "") -> str:
    full = f"{subdir.strip('/')}/{rel_path}" if subdir else rel_path
    enc = "/".join(urllib.parse.quote(p, safe="") for p in full.split("/"))
    return f"{endpoint}/{repo}/resolve/main/{enc}"


def fetch_safetensors_header_keys(url: str, token: str | None) -> tuple[list[str], int]:
    code, head8 = http_get_bytes(url, token=token, extra_headers={"Range": "bytes=0-7"})
    if code not in (200, 206) or len(head8) != 8:
        return [], code
    hdr_len = struct.unpack("<Q", head8)[0]
    if not (0 < hdr_len <= 50_000_000):
        return [], code
    code2, hdr_bytes = http_get_bytes(url, token=token, extra_headers={"Range": f"bytes=8-{8 + hdr_len - 1}"})
    if code2 not in (200, 206) or len(hdr_bytes) != hdr_len:
        return [], code2
    hdr = json.loads(hdr_bytes.decode("utf-8"))
    return sorted(k for k in hdr.keys() if k != "__metadata__"), 200


def fetch_remote_safetensors_keys(endpoint: str, repo: str, token: str | None, subdir: str = "") -> tuple[list[str], str, dict[str, Any] | None]:
    """Fetch tensor keys for Full checkpoints (index/single safetensors) or PEFT LoRA adapters."""
    code, idx = http_get_json(_file_url(endpoint, repo, "model.safetensors.index.json", subdir), token=token)
    if code == 200 and isinstance(idx, dict) and isinstance(idx.get("weight_map"), dict):
        return sorted(idx["weight_map"].keys()), "index.json", None

    keys, scode = fetch_safetensors_header_keys(_file_url(endpoint, repo, "model.safetensors", subdir), token=token)
    if scode == 200 and keys:
        return keys, "single_safetensors", None

    # Check PEFT LoRA adapter
    acode, acfg = http_get_json(_file_url(endpoint, repo, "adapter_config.json", subdir), token=token)
    if acode == 200 and isinstance(acfg, dict):
        lkeys, lcode = fetch_safetensors_header_keys(_file_url(endpoint, repo, "adapter_model.safetensors", subdir), token=token)
        return lkeys, ("peft_lora" if lcode == 200 else f"peft_lora_header_http={lcode}"), acfg

    return [], f"unavailable(http={scode})", None


def classify_license(lic: str | None) -> str:
    t = str(lic or "").strip().lower()
    if not t:
        return "unspecified"
    if t in PERMISSIVE_LIC:
        return "permissive"
    if t in ATTRIBUTION_LIC:
        return "attribution"
    if any(k in t for k in RESTRICTED_LIC_KEYS):
        return "restricted"
    return "unspecified"


def sha12(obj: Any) -> str:
    if obj is None:
        return "none"
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8") if not isinstance(obj, (bytes, str)) else (
        obj.encode("utf-8") if isinstance(obj, str) else obj
    )
    return hashlib.sha256(raw).hexdigest()[:12]


def normalize_key_set(base_set: set[str], exp_set: set[str]) -> tuple[set[str], bool]:
    """Normalize optional missing leading 'model.' prefix when >80% of keys align."""
    if not base_set or not exp_set:
        return exp_set, False
    direct = len(base_set & exp_set)
    prefixed = len(base_set & {f"model.{k}" for k in exp_set})
    if prefixed > direct and prefixed >= int(0.8 * len(base_set)):
        return {(f"model.{k}" if f"model.{k}" in base_set else k) for k in exp_set}, True
    return exp_set, False


def inspect_repo(endpoint: str, repo: str, token: str | None, subdir: str = "") -> dict[str, Any]:
    api_code, info = http_get_json(f"{endpoint}/api/models/{repo}", token=token)
    info = info or {}
    card = info.get("cardData") or {}
    tags = [str(t) for t in (info.get("tags") or [])]
    gated = info.get("gated", False)
    lic = card.get("license") or next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), None)

    cfg_code, cfg = http_get_json(_file_url(endpoint, repo, "config.json", subdir), token=token)
    tok_code, tok_cfg = http_get_json(_file_url(endpoint, repo, "tokenizer_config.json", subdir), token=token)
    gen_code, gen_cfg = http_get_json(_file_url(endpoint, repo, "generation_config.json", subdir), token=token)
    tmpl_code, tmpl_bytes = http_get_bytes(_file_url(endpoint, repo, "chat_template.jinja", subdir), token=token)
    chat_tmpl = tmpl_bytes.decode("utf-8", errors="replace") if tmpl_code == 200 else (
        (tok_cfg or {}).get("chat_template") if isinstance(tok_cfg, dict) else None
    )

    keys, key_src, adapter_cfg = fetch_remote_safetensors_keys(endpoint, repo, token, subdir=subdir)
    non_mtp = [k for k in keys if not is_mtp_key(k)]
    mtp = [k for k in keys if is_mtp_key(k)]

    quant_hits: list[str] = []
    if QUANT_RE.search(repo):
        quant_hits.append("repo_name")
    if any(QUANT_RE.search(t) for t in tags):
        quant_hits.append("tags")
    if isinstance(cfg, dict) and cfg.get("quantization_config"):
        quant_hits.append("config.quantization_config")

    ablit_hits: list[str] = []
    if ABLIT_RE.search(repo):
        ablit_hits.append("repo_name")
    if any(ABLIT_RE.search(t) for t in tags):
        ablit_hits.append("tags")

    text_cfg = (cfg or {}).get("text_config") if isinstance(cfg, dict) else None
    if not isinstance(text_cfg, dict):
        text_cfg = cfg if isinstance(cfg, dict) else {}

    return {
        "repo": repo,
        "subdir": subdir,
        "api_http": api_code,
        "downloads": info.get("downloads"),
        "likes": info.get("likes"),
        "gated": gated,
        "license": lic,
        "license_tier": classify_license(lic),
        "base_model_tag": card.get("base_model"),
        "quant_hits": quant_hits,
        "ablit_hits": ablit_hits,
        "config_http": cfg_code,
        "architectures": (cfg or {}).get("architectures") if isinstance(cfg, dict) else None,
        "model_type": (cfg or {}).get("model_type") if isinstance(cfg, dict) else None,
        "vocab_size": text_cfg.get("vocab_size"),
        "hidden_size": text_cfg.get("hidden_size"),
        "num_hidden_layers": text_cfg.get("num_hidden_layers"),
        "has_vision_config": bool(isinstance(cfg, dict) and ("vision_config" in cfg or "visual" in str(cfg.get("model_type", "")))),
        "eos_token_id": (gen_cfg or {}).get("eos_token_id") if isinstance(gen_cfg, dict) else None,
        "eos_token": (tok_cfg or {}).get("eos_token") if isinstance(tok_cfg, dict) else None,
        "chat_template_sha": sha12(chat_tmpl),
        "key_source": key_src,
        "adapter_config": adapter_cfg,
        "total_keys": len(keys),
        "non_mtp_keys": non_mtp,
        "mtp_keys_count": len(mtp),
        "tok_http": tok_code,
        "gen_http": gen_code,
    }


def compare_to_base(base: dict[str, Any], exp: dict[str, Any]) -> dict[str, Any]:
    flags: list[str] = []
    verdict = "PASS"

    if exp["quant_hits"]:
        flags.append(f"QUANT_TRAP({','.join(exp['quant_hits'])})")
        verdict = "REJECT"
    if exp["ablit_hits"]:
        flags.append(f"ABLITERATED_TRAP({','.join(exp['ablit_hits'])})")
        verdict = "REJECT"
    base_is_instruct = not is_pretrain_base_name(base.get("repo"))
    raw_bm = exp.get("base_model_tag")
    bm_list = [raw_bm] if isinstance(raw_bm, str) else (list(raw_bm) if isinstance(raw_bm, list) else [])
    if base_is_instruct and any(is_pretrain_base_name(str(b)) for b in bm_list):
        flags.append(f"BASE_LINEAGE_MISMATCH({','.join(str(b) for b in bm_list)})")
        if verdict == "PASS":
            verdict = "QUARANTINE"
    if exp["gated"]:
        flags.append(f"GATED({exp['gated']})")
        if verdict == "PASS":
            verdict = "BLOCKED_GATED"

    base_set = set(base["non_mtp_keys"])
    exp_set = set(exp["non_mtp_keys"])
    arch_status = "UNKNOWN"
    miss: list[str] = []
    extra: list[str] = []

    if exp.get("adapter_config") is not None:
        acfg = exp["adapter_config"]
        r = acfg.get("r")
        vis_lora = [k for k in exp_set if any(v in k for v in ("vision_tower", "visual", "embed_vision", "multi_modal_projector"))]
        lm_lora = [k for k in exp_set if k not in vis_lora]
        if exp_set and len(lm_lora) == 0 and len(vis_lora) > 0:
            arch_status = f"FAIL_LORA_VISION_ONLY(r={r},vis={len(vis_lora)},lm=0)"
            flags.append(arch_status)
            verdict = "REJECT"
        else:
            arch_status = f"LORA_OK(r={r},lm={len(lm_lora)},vis={len(vis_lora)})"
            if r is not None and int(r) <= 4:
                flags.append(f"LOW_RANK_LORA(r={r})")
    elif base_set and exp_set:
        norm_exp, prefix_fixed = normalize_key_set(base_set, exp_set)
        miss = sorted(base_set - norm_exp)
        extra = sorted(norm_exp - base_set)
        if not miss and not extra:
            arch_status = "EXACT(prefix_norm)" if prefix_fixed else "EXACT"
            if prefix_fixed:
                flags.append("PREFIX_NORM(added_model.)")
        elif not miss and extra == ["lm_head.weight"]:
            arch_status = "EXACT(+untied_lm_head)"
            flags.append("UNTIED_LM_HEAD")
        elif not extra and miss and all(k.startswith(VISUAL_PREFIXES) for k in miss):
            arch_status = f"GRAFT_VISUAL_OK(miss_vis={len(miss)})"
            flags.append(arch_status)
            if verdict == "PASS":
                verdict = "GRAFT_VISUAL"
        else:
            arch_status = f"FAIL_KEYS(miss={len(miss)},extra={len(extra)})"
            flags.append(arch_status)
            verdict = "REJECT"
    elif exp["gated"]:
        arch_status = "GATED_UNREADABLE"
    else:
        arch_status = f"KEYS_UNAVAILABLE({exp['key_source']})"
        flags.append(arch_status)
        if verdict == "PASS":
            verdict = "WARN"

    if exp["vocab_size"] and base["vocab_size"] and exp["vocab_size"] != base["vocab_size"]:
        flags.append(f"VOCAB_MISMATCH({exp['vocab_size']}!={base['vocab_size']})")
        verdict = "REJECT"
    if exp["hidden_size"] and base["hidden_size"] and exp["hidden_size"] != base["hidden_size"]:
        flags.append(f"HIDDEN_MISMATCH({exp['hidden_size']}!={base['hidden_size']})")
        verdict = "REJECT"
    if exp["num_hidden_layers"] and base["num_hidden_layers"] and exp["num_hidden_layers"] != base["num_hidden_layers"]:
        flags.append(f"LAYERS_MISMATCH({exp['num_hidden_layers']}!={base['num_hidden_layers']})")
        verdict = "REJECT"

    tmpl_diff = (
        exp["chat_template_sha"] != "none"
        and base["chat_template_sha"] != "none"
        and exp["chat_template_sha"] != base["chat_template_sha"]
    )
    eos_diff = (
        exp["eos_token_id"] is not None
        and base["eos_token_id"] is not None
        and exp["eos_token_id"] != base["eos_token_id"]
    )
    if tmpl_diff:
        flags.append("CHAT_TEMPLATE_DIFF(needs_G4)")
    if eos_diff:
        flags.append(f"EOS_DIFF({exp['eos_token_id']}!={base['eos_token_id']})")
    if exp["license_tier"] in ("restricted", "unspecified"):
        flags.append(f"LIC_{exp['license_tier'].upper()}({exp['license']})")

    return {
        "repo": exp["repo"],
        "subdir": exp["subdir"],
        "downloads": exp["downloads"],
        "likes": exp["likes"],
        "gated": exp["gated"],
        "license": exp["license"],
        "license_tier": exp["license_tier"],
        "arch_status": arch_status,
        "non_mtp_count": len(exp["non_mtp_keys"]),
        "mtp_count": exp["mtp_keys_count"],
        "miss_count": len(miss),
        "extra_count": len(extra),
        "miss_sample": miss[:5],
        "extra_sample": extra[:5],
        "chat_template_diff": tmpl_diff,
        "eos_diff": eos_diff,
        "flags": flags,
        "verdict": verdict,
    }


def parse_experts(expert_args: list[str], manifest_path: Path | None) -> list[tuple[str, str, str]]:
    """Return list of (name, repo, subdir); accepts name=org/repo or name=org/repo::SUBDIR."""
    out: list[tuple[str, str, str]] = []
    if manifest_path:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, dict) and v.get("hf_repo"):
                    out.append((k, v["hf_repo"], v.get("subdir", "")))
        elif isinstance(data, list):
            for it in data:
                if isinstance(it, dict) and it.get("hf_repo"):
                    out.append((it.get("name", it["hf_repo"]), it["hf_repo"], it.get("subdir", "")))
    for item in expert_args:
        name, rhs = item.split("=", 1) if "=" in item else (item.split("/")[-1], item)
        repo, subdir = rhs.split("::", 1) if "::" in rhs else (rhs, "")
        out.append((name.strip(), repo.strip(), subdir.strip()))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Gate 1 & Remote Gate 2: HF Pre-Merge Expert Auditor")
    ap.add_argument("--base", required=True, help="Base HF repo ID (e.g. Qwen/Qwen3.6-27B)")
    ap.add_argument("--expert", action="append", default=[], help="Candidate expert as name=org/repo[::subdir] (repeatable)")
    ap.add_argument("--manifest", type=Path, default=None, help="Optional JSON manifest with {name: {hf_repo: ...}}")
    ap.add_argument("--hf-endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
    ap.add_argument("--token-file", type=Path, default=None, help="Optional file containing HF token (never logged)")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    endpoint = args.hf_endpoint.rstrip("/")
    token = args.token_file.read_text(encoding="utf-8").strip() if args.token_file and args.token_file.is_file() else os.environ.get("HF_TOKEN")

    experts = parse_experts(args.expert, args.manifest)
    if not experts:
        ap.error("Provide at least one --expert or --manifest")

    print(f"[G1/G2] Inspecting Base: {args.base} via {endpoint}", file=sys.stderr)
    base_info = inspect_repo(endpoint, args.base, token)
    results: dict[str, Any] = {
        "base": {k: v for k, v in base_info.items() if k != "non_mtp_keys"},
        "base_non_mtp_count": len(base_info["non_mtp_keys"]),
        "experts": {},
    }

    rows: list[str] = [
        "| Expert | HF Repo | DL | Gated | License | Keys | Arch Status | Tmpl/EOS | Verdict | Flags |",
        "| :--- | :--- | ---: | :---: | :--- | ---: | :--- | :---: | :---: | :--- |",
    ]
    any_reject = False
    for name, repo, subdir in experts:
        print(f"[G1/G2] Inspecting {name:14s} <- {repo}" + (f"::{subdir}" if subdir else ""), file=sys.stderr)
        exp_info = inspect_repo(endpoint, repo, token, subdir=subdir)
        cmp_res = compare_to_base(base_info, exp_info)
        results["experts"][name] = cmp_res
        if cmp_res["verdict"] in ("REJECT", "QUARANTINE"):
            any_reject = True
        diff_str = ("T" if cmp_res["chat_template_diff"] else "-") + "/" + ("E" if cmp_res["eos_diff"] else "-")
        rows.append(
            f"| `{name}` | `{repo}` | {cmp_res['downloads'] or '-'} | {cmp_res['gated']} | "
            f"{cmp_res['license'] or 'none'} ({cmp_res['license_tier']}) | {cmp_res['non_mtp_count']} | "
            f"{cmp_res['arch_status']} | {diff_str} | **{cmp_res['verdict']}** | {', '.join(cmp_res['flags']) or 'clean'} |"
        )

    print("\n".join(rows))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\n[SAVED] {args.out_json}", file=sys.stderr)
    return 2 if any_reject else 0


if __name__ == "__main__":
    raise SystemExit(main())
