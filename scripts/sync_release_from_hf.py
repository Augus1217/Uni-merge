#!/usr/bin/env python3
"""Bootstrap or update a releases/registry.json series entry directly from a published HF Model Card.

Parses the standardized Uni-merge HuggingFace README.md (YAML frontmatter, General Benchmarks table,
Specialist Benchmarks table, Merged Experts roster, and optional gguf/ section) so new model releases
can be added to releases/registry.json without manual score transcription, then rendered across
README.md, README_ZH.md, and docs/index.html via scripts/sync_release_surfaces.py.
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import date
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
REGISTRY_PATH = REPO_ROOT / "releases/registry.json"


def _strip_md(cell: str) -> str:
    s = cell.strip()
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"\*([^*]+)\*", r"\1", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    return s.strip()


def _parse_md_link(cell: str) -> Any:
    m = re.match(r"^\s*\[([^\]]+)\]\(([^)]+)\)\s*$", cell.strip())
    if m:
        return {"name": m.group(1).strip(), "url": m.group(2).strip()}
    return _strip_md(cell)


def _extract_tables(md: str) -> list[tuple[str, list[str], list[list[str]]]]:
    """Extract (nearest_heading, headers, rows) for every Markdown pipe table."""
    lines = md.splitlines()
    heading = ""
    out: list[tuple[str, list[str], list[list[str]]]] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("#"):
            heading = line.lstrip("#").strip()
            i += 1
            continue
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            hdrs = [_strip_md(c) for c in line.strip("|").split("|")]
            i += 2
            rows: list[list[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cols = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                rows.append(cols)
                i += 1
            out.append((heading, hdrs, rows))
            continue
        i += 1
    return out


def parse_hf_model_card(repo_id: str, readme_text: str, *, scale: str, series_id: str, method: str) -> dict[str, Any]:
    """Parse a Uni-merge HF README.md into a docs/index.html-compatible checkpoint payload."""
    base_models = re.findall(r"^-\s+([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)\s*$", readme_text.split("---", 2)[1] if readme_text.startswith("---") else "", flags=re.M)
    base_id = base_models[0] if base_models else "Unknown/Base"

    tables = _extract_tables(readme_text)
    common_rows: list[list[str]] = []
    llm_rows: list[list[str]] = []
    mllm_rows: list[list[str]] = []
    roster_rows: list[list[Any]] = []
    reasoning_candidates: list[tuple[float, list[str]]] = []

    mllm_cat_hints = ("spatial", "vision", "ocr", "document", "gui", "grounding", "chart", "visual", "embodied", "video", "medical multimodal")
    reasoning_benches = {"GPQA-Diamond", "AIME-2026", "AIME-2025", "LiveCodeBench", "MATH-500"}

    for heading, hdrs, rows in tables:
        hl = heading.lower()
        hdr_lower = [h.lower() for h in hdrs]
        if "general" in hl and "benchmark" in hdr_lower and "base" in hdr_lower:
            for r in rows:
                bname = _strip_md(r[0])
                if "avg" in bname.lower() or "average" in bname.lower():
                    continue
                bval = float(re.search(r"-?\d+(?:\.\d+)?", _strip_md(r[1])).group(0))
                mval = float(re.search(r"-?\d+(?:\.\d+)?", _strip_md(r[2])).group(0))
                dval = mval - bval
                mod = "MLLM" if any(k in bname.lower() for k in ("mm", "hallusion", "blink", "cv-bench")) else "LLM"
                common_rows.append([bname, mod, f"{bval:.2f}", "vLLM BF16", "General", f"{mval:.2f}", f"{dval:+.2f} pp"])
        elif "specialist" in hl and "benchmark" in hdr_lower:
            b_col = hdr_lower.index("benchmark")
            cat_col = 0 if b_col == 1 else -1
            base_col = hdr_lower.index("base")
            merge_col = base_col + 1
            for r in rows:
                bname = _strip_md(r[b_col])
                cat = _strip_md(r[cat_col]) if cat_col >= 0 else "Specialist"
                if "avg" in bname.lower() or "average" in bname.lower() or "avg" in cat.lower():
                    continue
                bval = float(re.search(r"-?\d+(?:\.\d+)?", _strip_md(r[base_col])).group(0))
                mval = float(re.search(r"-?\d+(?:\.\d+)?", _strip_md(r[merge_col])).group(0))
                dval = mval - bval
                if bname in reasoning_benches and dval > 0:
                    reasoning_candidates.append((dval, [bname, "—", f"{bval:.2f}", f"{mval:.2f}", f"{dval:+.2f} pp"]))
                target = mllm_rows if any(k in cat.lower() for k in mllm_cat_hints) else llm_rows
                target.append([bname, cat, f"{bval:.2f}", "vLLM BF16", f"{mval:.2f}", f"{dval:+.2f} pp", "Improved" if dval > 0 else "Tracked"])
        elif "expert" in hl and any("expert" in h for h in hdr_lower):
            for r in rows:
                roster_rows.append([_parse_md_link(r[0])] + [_strip_md(c) for c in r[1:]])

    reasoning_candidates.sort(key=lambda x: x[0], reverse=True)
    top3_reasoning = [row for _, row in reasoning_candidates[:3]]
    r_names = {row[0] for row in top3_reasoning}
    llm_rows = [r for r in llm_rows if r[0] not in r_names]

    if common_rows:
        g_base = sum(float(r[2]) for r in common_rows) / len(common_rows)
        g_merg = sum(float(r[5]) for r in common_rows) / len(common_rows)
        g_tag = f"General-{len(common_rows)}"
        common_rows.append([f"{g_tag} Average", f"All-{len(common_rows)}", f"{g_base:.2f}", "—", f"{len(common_rows)}/{len(common_rows)}", f"{g_merg:.2f}", f"{g_merg - g_base:+.2f} pp ({g_merg / max(g_base, 1e-6) * 100:.2f}%)"])

    return {
        "model": repo_id,
        "base": {"name": base_id, "url": f"https://huggingface.co/{base_id}"},
        "headers": {
            "highlights": ["Metric", "Base", "Merged", "Score / Gain"],
            "family": ["Model", "Base", "Method", "General Avg", "All-Bench Avg"],
            "roster": ["Expert (HF Repo)", "Form", "Modality", "Domain", "Evaluation Benchmarks"],
            "common": ["Benchmark", "Modality", "Base", "Protocol", "Scope", "Merged", "Δ vs Base"],
            "matrix": [],
            "llm": ["Benchmark", "Domain", "Base", "Protocol", "Merged", "Δ vs Base", "Status"],
            "mllm": ["Benchmark", "Domain", "Base", "Protocol", "Merged", "Δ vs Base", "Status"],
            "expertDetails": [],
            "reasoning": ["Benchmark", "Samples", "Base", "Merged", "Δ vs Base"],
            "specs": ["Item", "Value"],
        },
        "highlights": [],
        "family": [[f"{repo_id.split('/')[-1]} *(this repo)*", base_id.split("/")[-1], method, "—", "—"]],
        "roster": roster_rows,
        "common": common_rows,
        "matrix": [],
        "llm": llm_rows,
        "mllm": mllm_rows,
        "expertDetails": [],
        "reasoning": top3_reasoning,
        "specs": [
            ["Release series", series_id],
            ["Base model", {"name": base_id, "url": f"https://huggingface.co/{base_id}"}],
            ["Merged experts", f"{len(roster_rows)} Specialists"],
            ["Merge algorithm", method],
            ["License", "Apache-2.0"],
        ],
        "coverage": f"Imported from HuggingFace model card ({repo_id}) on {date.today().isoformat()}.",
        "coverageZh": f"同步自 HuggingFace 模型卡（{repo_id}），日期 {date.today().isoformat()}。",
        "transformers": f'import torch\nfrom transformers import AutoModelForImageTextToText, AutoProcessor\n\nmodel_id = "{repo_id}"\nprocessor = AutoProcessor.from_pretrained(model_id)\nmodel = AutoModelForImageTextToText.from_pretrained(\n    model_id, torch_dtype=torch.bfloat16, device_map="auto"\n)\n',
        "vllm": f"vllm serve {repo_id} --dtype bfloat16 --max-model-len 32768",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Parse a published HF Model Card into a Uni-merge registry entry.")
    ap.add_argument("--repo", required=True, help="HuggingFace repo ID (e.g. inclusionAI/Uni-Merge-Qwen3.6-27B-General-11in1)")
    ap.add_argument("--series-id", required=True, help="Series key in releases/registry.json (e.g. Qwen3.6-27B-11in1)")
    ap.add_argument("--scale", required=True, help="Scale label (e.g. 27B, 31B, 0.8B)")
    ap.add_argument("--method", default="TR-CalibFlow", help="Merging method summary")
    ap.add_argument("--readme-file", type=Path, help="Optional local README.md path (avoids network fetch)")
    ap.add_argument("--out-json", type=Path, help="Write parsed checkpoint JSON to this path instead of stdout")
    args = ap.parse_args()

    if args.readme_file:
        text = args.readme_file.read_text(encoding="utf-8")
    else:
        from huggingface_hub import hf_hub_download  # type: ignore

        text = Path(hf_hub_download(repo_id=args.repo, filename="README.md", force_download=True)).read_text(encoding="utf-8")

    payload = parse_hf_model_card(args.repo, text, scale=args.scale, series_id=args.series_id, method=args.method)
    rendered = json.dumps({args.scale: payload}, indent=2, ensure_ascii=False)
    if args.out_json:
        args.out_json.write_text(rendered + "\n", encoding="utf-8")
        print(f"[PARSED_OK] wrote {args.out_json} (common={len(payload['common'])}, llm={len(payload['llm'])}, mllm={len(payload['mllm'])}, roster={len(payload['roster'])})")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
