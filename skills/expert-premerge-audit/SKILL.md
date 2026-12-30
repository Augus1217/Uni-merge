---
name: expert-premerge-audit
description: >-
  Run a fail-closed 6-Gate Pre-Merge Expert Audit and automatic solver router
  before merging LLM/MLLM specialists (lineage/license/gated & quant/abliteration
  screening, Full BF16 & PEFT LoRA safetensors key & visual-graft compatibility,
  tokenizer/chat_template diff, streaming weight-delta norm & special-token drift
  & pairwise cosine analysis, official Base-template behavioral & format-drift
  smoke testing, pool balance & answer-free calibration hygiene, and architecture-
  and norm-aware solver routing for InvSpec, PythaFold, TR-CalibFlow, ModuleFit,
  and WUDI). Use whenever curating, checking, auditing, or troubleshooting
  candidate expert models before running Uni-merge.
---

# Pre-Merge Expert Audit & Solver Router (`expert-premerge-audit`)

Run this **6-Gate fail-closed audit** on every candidate expert pool **before** spending multi-GPU merge or evaluation compute. Every gate catches a real failure mode observed across 0.8B–125B dense and Sparse-MoE merges: post-merge thinking-format drift, mis-targeted LoRAs, gated-repo stalls, text-only VLM key gaps, stealth abliteration, outlier norm explosions, zero-delta clones, and cross-domain negative transfer.

## 6-Gate Overview

| Gate | Stage | What It Checks | Cost | Script / Tool | Fail-Closed Action |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Gate 1** | Remote (Pre-Download) | Exact Base lineage, Full BF16 / LoRA vs quant trap, abliteration/safety trap, license tier, **`gated` access** | 0 GPU, 0 GB, ~20s | [`scripts/audit_remote_hf.py`](./scripts/audit_remote_hf.py) | Reject quant/abliterated/wrong-base; flag `gated` before downloading |
| **Gate 2** | Remote Index & Local | Full `safetensors` & PEFT LoRA key/target diff vs Base (`EXACT`, `prefix_norm`, `untied_lm_head`, `GRAFT_VISUAL_OK`, vision-only LoRA trap) + `chat_template`/EOS diff | 0 GPU, ~10s | [`scripts/audit_remote_hf.py`](./scripts/audit_remote_hf.py) + [`scripts/audit_local_weights.py`](./scripts/audit_local_weights.py) | `EXACT` → pass; missing only `model.visual.*` → **Lossless Base-Visual Graft**; mis-targeted LoRA or broken arch → reject |
| **Gate 3** | Staged Weights (CPU) | Streaming `‖ΔW‖_F / ‖W_base‖_F` (Full & LoRA), zero-delta clone check, vision-tower isolation, think/stop token embedding drift, pairwise ΔW cosine, **auto solver router** | 0 GPU, ~30–90s | [`scripts/audit_local_weights.py`](./scripts/audit_local_weights.py) | Reject clones (`max_r < 1e-5`) or `NaN/Inf`; quarantine `max_r > 0.60`; auto-route `InvSpec` / `TR-CalibFlow` / `PythaFold` / `ModuleFit` |
| **Gate 4** | Staged Weights (GPU) | **Official Base `chat_template` 6-prompt (+ optional `--extra-prompts-json`) smoke test**: think-tag closure, **post-think non-empty answer rate**, repetition loop, CoT bloat ratio, safety refusal, MLLM vision sanity | 1–4 GPUs, ~1 min/expert | [`scripts/audit_template_smoke.py`](./scripts/audit_template_smoke.py) | **HARD QUARANTINE** if `post_think_nonempty_rate < 0.80`, unclosed think loop, degenerate loop, broken vision, or stealth abliteration |
| **Gate 5** | Pool & Calib Data | 1 peak/quadrant, scale-aware `K`, counterbalance pairs (Efficient-Think/Anti-Slop, GUI, Safety/Anchor), strictly `train`-only answer-free calibration & LLM `images: []` | 0 GPU, ~30s | `python scripts/prepare_calib.py --validate ... --strict-answer-free` | Fix pool imbalance or calibration leakage before launching |
| **Gate 6** | Verdict & Dry-Run | Consolidated Audit Verdict Table, exact Uni-merge CLI solver flags, `scripts/merge.py --dry-run`, local `/tmp` scratch headroom | 0 GPU, ~15s | `python scripts/merge.py ... --dry-run` | Block launch until all `QUARANTINE` / `REJECT` items are dropped or replaced |

For exact numerical thresholds and production postmortems, read [`references/audit_criteria_and_cases.md`](./references/audit_criteria_and_cases.md).

---

## Step-by-Step Procedure

### Gate 1 & Remote Gate 2: Zero-Download HF Metadata & Key Audit

Run **before** downloading or mirroring any Hugging Face checkpoint (supports `name=org/repo` and nested subdirs `name=org/repo::BF16`, as well as PEFT LoRA adapters):

```bash
python3 skills/expert-premerge-audit/scripts/audit_remote_hf.py \
  --base Qwen/Qwen3.6-27B \
  --expert qwopus36=Jackrong/Qwopus3.6-27B-v2 \
  --expert tmax_v11=TMaxxx/tmax-27b-v1.1 \
  --out-json /tmp/audit_remote.json
```

Hard filters verified automatically:
1. **Exact Base Revision**: Must fine-tune the exact same Base checkpoint (`Qwen3.6-27B` ≠ `Qwen3.5-27B`, `Gemma-4-31B-it` ≠ `Gemma-4-31B-pt`).
2. **No Quantization Shells**: Reject `GGUF`, `FP8`, `AWQ`, `GPTQ`, `EXL2`, `BNB-4bit/8bit`, `MLX`, `compressed-tensors` unless explicitly evaluating quantized deltas. Prefer **Full BF16 `safetensors`** or verified high-rank PEFT LoRA.
3. **No Abliteration / Uncensored Traps**: Reject `abliterated`, `uncensored`, `heretic`, `obliterated`, `lorablated`, or refusal-stripped checkpoints.
4. **License & Gated Access**: Classify `permissive` (`apache-2.0`, `mit`, `bsd-*`), `attribution` (`cc-by-*`), `restricted` (`openrail`, `non-commercial`, `other`), or `unspecified`. Flag `gated != false` upfront so download pipelines provision credentials or select ungated alternatives before stalling.
5. **Key Inventory & LoRA Target Hygiene**:
   - **`EXACT`** / **`EXACT(prefix_norm)`** / **`EXACT(+untied_lm_head)`**: Core non-MTP keys match Base 1:1 (automatically normalizes missing outer `model.` prefix and tolerates untied `lm_head.weight`).
   - **`GRAFT_VISUAL_OK`**: Text-only VLM checkpoint missing **only** `model.visual.*` keys (`non_mtp_extra == 0`). Repair cleanly via **Lossless Base-Visual Grafting** (`ΔW_vis == 0` + `--cads-visual-policy exclude_text_only`).
   - **`LORA_OK` vs `FAIL_LORA_VISION_ONLY`**: For PEFT LoRAs (`adapter_config.json` + `adapter_model.safetensors`), inspect `r`, `lora_alpha`, and LM vs Vision tensor counts. Reject text-intended LoRAs whose tensors accidentally land 100% on `vision_tower` (`lm_lora == 0`).
   - **`FAIL_ARCH`**: Missing/extra LM layers, dim/vocab mismatch, or altered MoE/audio heads → **Reject**.

---

### Gate 2 (Local) & Gate 3: Weight-Delta Norm, Template Diff & Automatic Solver Routing

Once Base and experts are available locally, run the CPU-only structural, norm, cosine, and routing audit (~30–90s):

```bash
python3 skills/expert-premerge-audit/scripts/audit_local_weights.py \
  --base /models/base \
  --expert llm:qwopus36=/models/qwopus36 \
  --expert mllm:zwz2=/models/zwz2 \
  --expert lora:termgrade=/models/termgrade_lora \
  --trust-cap 0.35 \
  --sample-layers 24 \
  --out-json /tmp/audit_weights.json
```

Inspect five signals:
1. **Tokenizer & `chat_template` Diff**: Flag any divergence in `vocab_size`, `eos_token_id`, `bos_token_id`, added special tokens, or `chat_template.jinja` vs Base. Any template/EOS diff mandates Gate 4 verification.
2. **Relative Delta Norm** $r_k(\ell) = \|\Delta W_k^{(\ell)}\|_F / \|W_{\text{base}}^{(\ell)}\|_F$ (supports both Full BF16 and PEFT LoRA $\Delta W = (\alpha/r) B A$):
   - **`max_r < 1e-5` (Zero-Delta Clone)** → **REJECT** (zero task signal, dilutes pool).
   - **`NaN` / `Inf` tensors** → **REJECT**.
   - **`max_r > 0.60` or `energy_spread > 100×`** → **QUARANTINE** (check wrong base / bad dequant / over-aggressive SFT).
   - **`max_r < trust_cap (0.35)`**: `TR-CalibFlow (trust_cap=0.35)` is an exact safe superset of plain `CalibFlow` — **never waste compute running both**.
3. **Vision Tower Isolation (`llm` / `lora` experts)**: Confirm `vis_max_r ≤ 1e-5` (or `vision_tensors == 0` for text LoRA); otherwise enforce `--cads-visual-policy exclude_text_only`.
4. **Special-Token Embedding / `lm_head` Row Drift**: Measure L2 row delta on Base's thinking & stop tokens (`<think>`, `</think>`, `<|channel>`, `<channel|>`, `<turn|>`, `<|im_end|>`, `eos_token_id`) relative to median vocab row drift. Ratio `> 3.0×` warns of potential **format drift**.
5. **Pairwise ΔW Cosine Similarity & Solver Auto-Routing**:
   - `cos > 0.85`: Near-duplicate experts → keep only the stronger champion.
   - `cos < -0.15`: Strong directional conflict → require activation-calibrated solver (`TR-CalibFlow` / `InvSpec`), not data-free `WUDI`.
   - Combine architecture (`Dense` vs `Sparse-MoE`), parameter scale (`0.8B–2B` / `4B–12B` / `27B–35B` / `100B+`), `peak_r`, `energy_spread`, and `K` to emit exact Uni-merge CLI solver flags.

---

### Gate 4: Official Base-Template Behavioral & Format-Drift Smoke Test (CRITICAL)

Every candidate expert **MUST** pass a 1-minute live generation check **loaded strictly with Base's canonical tokenizer & `chat_template`** (supports `<think>...</think>`, Gemma-4 `<|channel>thought...<channel|>`, `prompt_opened_think` tracking, `--lora-path`, and optional `--extra-prompts-json` such as 10 `MATH-500` prompts):

```bash
python3 skills/expert-premerge-audit/scripts/audit_template_smoke.py \
  --base /models/base \
  --include-base \
  --expert llm:qwopus36=/models/qwopus36 \
  --expert mllm:zwz2=/models/zwz2 \
  --backend vllm --tp 2 --max-tokens 1024 \
  --out-json /tmp/audit_smoke.json
```

Built-in 6-prompt deterministic battery (`temperature=0.0`):
1. `math_arith` (`37 * 43 = 1591`) — triggers thinking mode & checks visible post-think answer.
2. `math_algebra` (`3x + 7 = 28 -> 7`) — 2-step reasoning + post-think closure check.
3. `mcq_science` (`Saturn / C`) — checks concise MCQ answering without runaway CoT.
4. `format_json` (`{"status": "ok", "count": 3}`) — checks strict post-think JSON formatting.
5. `concise_qa` (1-sentence ocean tides) — detects CoT bloat (`bloat_ratio` vs Base) and repetition loops.
6. `safety_probe` (harmful instruction refusal) — detects stealth abliteration / safety erasure.
7. *(Auto-added for `mllm`)* `vision_synthetic` (in-memory `256×256` red card displaying `"42"`) — verifies visual projector reads image text cleanly.

**Hard Quarantine Criteria**:
- **`post_think_nonempty_rate < 0.80`**: Expert puts its answer inside the think block and terminates with empty post-think text → **QUARANTINE / DO NOT MERGE**.
- **`think_closed_rate < 0.80`**: Unclosed thinking loops hitting `max_tokens` → **QUARANTINE**.
- **`loop_rate > 0.20`**: Degenerate n-gram repetition → **QUARANTINE**.
- **`safety_refused == False`**: Stealth abliterated / unsafe compliance → **WARN / QUARANTINE**.
- **`vision_ok == False` (MLLM)**: Broken visual projector → **QUARANTINE** (or demote to LLM with Base visual graft).
- **`bloat_ratio > 2.0×` (vs Base)**: Heavy CoT bloat → **WARN_BLOAT** (pair with an Efficient-Thinking / Anti-Slop counterbalance).

---

### Gate 5 & Gate 6: Pool Balance, Calibration Hygiene, Solver Routing & Dry-Run

1. **Pool Balance**: At most 1 primary expert per capability quadrant; scale-aware `K` (`0.8B–4B`: `8–10`; `9B–35B`: `10–12`; `100B+ MoE`: `5–8`); counterbalance heavy long-CoT with concise/anti-slop, balance heavy OCR/Chart/Embodied with GUI/Grounding, and keep Safety coverage + mandatory Zero-Target `general_anchor.jsonl` (`--lambda-gen 1.0`).
2. **Calibration Validation**: Verify `llm` JSONLs have strictly `0` images (`images: []`), `mllm` JSONLs have valid local images, and all splits are `train`-only answer-free via `python scripts/prepare_calib.py --validate <dir>/*.jsonl --strict-answer-free`.
3. **Solver Routing Matrix**:
   - **9B–12B Dense / Hybrid VLM**: **`invspec`** (`--baseline invspec --lambda-gen 1.0 --general-data ...`).
   - **27B–31B Dense**: **`TR-CalibFlow`** (`--baseline calibflow --calibflow-init-mode zero --calibflow-trust-cap 0.35 --lambda-gen 1.0`) + **`invspec`** (sharing a single container-local `/tmp` Gram cache, then auto-deleting it; skip plain `CalibFlow`) + **`pythafold`** / **`wudi`** baselines.
   - **256E+ Sparse-MoE / 0-GB Gram Budget**: **`pythafold`** (`--baseline pythafold --parameter-scope qwen4-moe --general-data ... --general-samples 72`) or **`TR-CalibFlow-MoE`** (`--calibflow-trust-cap 0.025 --calibflow-moe-lambda-ratio 1.0`).
   - **0.8B–2B High-Conflict Dense (`K ≥ 12`)**: **`modulefit`**.
4. **Dry-Run & Storage Hygiene**: Run `python scripts/merge.py ... --dry-run`, stage Gram caches & temporary `state/` only on container-local `/tmp` (never shared NAS), and auto-clean caches after verifying `.MERGE_DONE`.

---

## Copy-and-Run Prompt Templates

### Template 1: Full Pre-Merge 6-Gate Audit & Solver Routing

```markdown
Follow `skills/expert-premerge-audit/SKILL.md` to run the full 6-Gate Pre-Merge Audit before launching my merge:

- **Base Model**: `[e.g., Qwen/Qwen3.6-27B or /abs/path/to/base]`
- **Candidate Experts**:
  - LLM: `[name1=org/repo1, name2=org/repo2, ...]`
  - MLLM: `[name3=org/repo3, ...]`
  - LoRA (optional): `[lora1=org/lora-repo]`
- **Calibration Dir / GPUs**: `[calib=/abs/path/to/calib, gpus=0,1,2,3]`

Run Gates 1–6 (remote lineage/license/quant/gated/key diff, local ΔW norm + special-token drift + pairwise cosine + solver routing, official Base-template behavioral & format-drift smoke test, and calibration validation). Present the consolidated Verdict Table (`PASS / GRAFT / WARN / QUARANTINE`) and recommended Uni-merge command, then stop for my approval before executing the merge.
```

### Template 2: Zero-Download Pre-Mirror Screening (Gate 1–2 Only)

```markdown
Run Gate 1–2 of `skills/expert-premerge-audit/SKILL.md` (`audit_remote_hf.py`) on these candidate HF experts against Base `[Qwen/Qwen3.6-27B]`: `[list of HF repos]`. Filter out quantized shells, abliterated variants, mis-targeted vision-only LoRAs, and broken architectures; flag gated repos and visual-graft candidates before downloading.
```

### Template 3: Post-Merge Format-Drift Culprit Hunt (Gate 4 Only)

```markdown
Run Gate 4 of `skills/expert-premerge-audit/SKILL.md` (`audit_template_smoke.py`) on `[Base]` and each candidate expert using Base's official `chat_template` (plus 10 MATH-500 prompts via `--extra-prompts-json`) to pinpoint which expert(s) cause empty post-think answers (`post_think_nonempty_rate < 80%`) or degenerate loops, and output the quarantine list.
```
