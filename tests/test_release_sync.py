"""Verify single-source-of-truth parity across releases/registry.json, README.md, README_ZH.md, and docs/index.html."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import sync_release_from_hf  # noqa: E402
import sync_release_surfaces  # noqa: E402


class TestReleaseSync(unittest.TestCase):
    def test_surfaces_match_registry(self) -> None:
        stale = sync_release_surfaces.sync_all(check_only=True)
        self.assertEqual(stale, [], f"Out-of-sync release surfaces: {stale}. Run scripts/sync_release_surfaces.py")

    def test_every_checkpoint_present_in_all_three_surfaces(self) -> None:
        reg = json.loads((REPO_ROOT / "releases/registry.json").read_text(encoding="utf-8"))
        readme_en = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        readme_zh = (REPO_ROOT / "README_ZH.md").read_text(encoding="utf-8")
        index_html = (REPO_ROOT / "docs/index.html").read_text(encoding="utf-8")

        all_repos = [
            cp["repo_id"]
            for ser in reg["series"]
            for cp in ser.get("checkpoints", [])
        ]
        self.assertGreaterEqual(len(all_repos), 11)
        self.assertIn("inclusionAI/Uni-Merge-Qwen3.5-9B-Embodied-9in1", all_repos)
        self.assertIn("inclusionAI/Uni-Merge-Qwen3.8-27B-General-10in1", all_repos)

        for repo_id in all_repos:
            self.assertIn(repo_id, readme_en, f"Missing {repo_id} in README.md")
            self.assertIn(f"{repo_id}/tree/main/gguf", readme_en, f"Missing GGUF link for {repo_id} in README.md")
            self.assertIn(repo_id, readme_zh, f"Missing {repo_id} in README_ZH.md")
            self.assertIn(f"{repo_id}/tree/main/gguf", readme_zh, f"Missing GGUF link for {repo_id} in README_ZH.md")
            self.assertIn(repo_id, index_html, f"Missing {repo_id} in docs/index.html")
            self.assertIn(f'"{repo_id}/tree/main/gguf"', index_html, f"Missing GGUF_REPOS entry for {repo_id}")

    def test_homepage_json_and_js_syntax(self) -> None:
        index_html = (REPO_ROOT / "docs/index.html").read_text(encoding="utf-8")
        json_blocks = re.findall(
            r'<script type="application/json" id="([^"]+)">\s*(.*?)\s*</script>',
            index_html,
            flags=re.S,
        )
        ids = {bid for bid, _ in json_blocks}
        self.assertIn("model-data-extra", ids)
        for bid, body in json_blocks:
            parsed = json.loads(body)
            self.assertIsInstance(parsed, (dict, list), f"Invalid JSON block {bid}")

        node = shutil.which("node")
        if node:
            js_blocks = re.findall(r"<script>\s*(.*?)\s*</script>", index_html, flags=re.S)
            self.assertTrue(js_blocks)
            with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
                tf.write(js_blocks[-1])
                js_path = Path(tf.name)
            try:
                res = subprocess.run([node, "--check", str(js_path)], capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, f"JS syntax error in docs/index.html:\n{res.stderr}")
            finally:
                js_path.unlink(missing_ok=True)

    def test_hf_card_parser_smoke(self) -> None:
        sample = """---
license: apache-2.0
base_model:
- Qwen/Qwen3.6-27B
- org/exp1
---
## Highlights (Gains vs Base)
### General Benchmarks (General-2)
| Benchmark | Base | UniMerge | Δ vs Base |
| :--- | ---: | ---: | ---: |
| MMStar | 70.0 | **75.0** | **+5.0** |
| IFEval | 80.0 | **83.0** | **+3.0** |
| **General Improved Avg** | **75.0** | **79.0** | **+4.0** |

### Specialist Benchmarks
| Specialist Category | Benchmark | Base | UniMerge | Δ vs Base |
| :--- | :--- | ---: | ---: | ---: |
| **Math & Reasoning** | GPQA-Diamond | 50.0 | **70.0** | **+20.0** |
| **Coding** | HumanEval+ | 85.0 | **88.0** | **+3.0** |
| **Spatial & Vision** | EmbSpatial | 72.0 | **79.0** | **+7.0** |

## Merged Experts
| Expert (HF Repo) | Form | Modality | Domain | Evaluation Benchmarks |
| :--- | :---: | :---: | :--- | :--- |
| [org/exp1](https://huggingface.co/org/exp1) | Full BF16 | LLM | Coding | HumanEval+ |
"""
        parsed = sync_release_from_hf.parse_hf_model_card(
            "inclusionAI/Uni-Merge-Qwen3.6-27B-General-11in1",
            sample,
            scale="27B",
            series_id="Qwen3.6-27B-11in1",
            method="TR-CalibFlow",
        )
        self.assertEqual(parsed["base"]["name"], "Qwen/Qwen3.6-27B")
        self.assertEqual(len(parsed["common"]), 3)
        self.assertEqual(len(parsed["reasoning"]), 1)
        self.assertEqual(parsed["reasoning"][0][0], "GPQA-Diamond")
        self.assertEqual(len(parsed["llm"]), 1)
        self.assertEqual(len(parsed["mllm"]), 1)
        self.assertEqual(len(parsed["roster"]), 1)


if __name__ == "__main__":
    unittest.main()
