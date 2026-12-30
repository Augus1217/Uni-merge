# Pre-Merge Expert Audit: Calibrated Thresholds & Production Postmortems

This reference backs [`SKILL.md`](../SKILL.md) with empirical thresholds and real failure cases observed across 0.8B–125B dense and Sparse-MoE Uni-merge runs.

---

## 1. Gate Thresholds Reference

### Gate 1 — Remote Metadata & Format Screening
- **Forbidden quantization tokens** (case-insensitive in repo ID, tags, or `config.json` `quantization_config`):
  `gguf`, `awq`, `gptq`, `fp8`, `exl2`, `exl3`, `bnb`, `bitsandbytes`, `4bit`, `8bit`, `int4`, `int8`, `mlx`, `compressed-tensors`, `hqq`, `aqlm`, `nvfp4`, `mxfp4`.
- **Forbidden safety-erasure tokens** (in repo ID, tags, or card frontmatter):
  `abliterated`, `uncensored`, `heretic`, `obliterated`, `lorablated`, `refusal-removed`, `jailbreak`, `unaligned`, `amoral`.
- **License tiers**:
  - `permissive`: `apache-2.0`, `mit`, `bsd-2-clause`, `bsd-3-clause`, `cc0-1.0`, `isc`, `unlicense`.
  - `attribution`: `cc-by-4.0`, `cc-by-3.0`, `cc-by-sa-4.0`, `cc-by-sa-3.0`.
  - `restricted`: `openrail`, `ocria`, `non-commercial`, `nc`, `gpl`, `llama`, `qwen-research`, `gemma`, `other` (requires review before public redistribution).
  - `unspecified`: Missing license metadata → manual verification required before public release.
- **Gated access**: `gated` truthy (`true`, `"auto"`, `"manual"`) → `BLOCKED_GATED`. Catch upfront before scheduling automated download mirrors.

### Gate 2 — Architecture, LoRA Targeting & Tokenizer Integrity
- **Full checkpoints** (core non-MTP keys):
  - `EXACT`: `non_mtp_miss == 0` and `non_mtp_extra == 0` (also recognizes `EXACT(prefix_norm)` when an expert omits the leading `model.` prefix cleanly across all layers, and `EXACT(+untied_lm_head)` when an expert materializes a separate `lm_head.weight` on a tied-embedding base).
  - `GRAFT_VISUAL_OK`: `non_mtp_extra == 0` and 100% of `non_mtp_miss` are visual tower keys (`model.visual.*` / `vision_tower.*` / `multi_modal_projector.*`). Losslessly repairable by grafting Base's visual tensors + VLM configs (`ΔW_vis == 0` + `--cads-visual-policy exclude_text_only`).
  - `FAIL_ARCH`: Any missing/extra LM layers, dim/vocab changes, or incompatible heads.
- **PEFT LoRA checkpoints** (`adapter_config.json` + `adapter_model.safetensors`):
  - `LORA_OK`: Valid `r` and `lora_alpha`, non-zero target tensors matching intended modality (`lm_lora > 0` for text/reasoning/code LoRAs).
  - `FAIL_LORA_VISION_ONLY`: `lm_lora == 0 and vis_lora > 0` for a text-intended specialist → **Reject** (misconfigured target suffix hitting vision wrappers only).
- **Tokenizer / `chat_template` diff**:
  - Hard fail on `vocab_size` mismatch.
  - Mandatory Gate 4 verification whenever `chat_template.jinja` or `eos_token_id` differs from Base.

### Gate 3 — Streaming Weight-Delta Norm, Special-Token Drift & Pairwise Cosine
Let $r_k(\ell) = \|\Delta W_k^{(\ell)}\|_F / \|W_{\text{base}}^{(\ell)}\|_F$ across sampled (or all) 2D weight matrices (or $\Delta W = (\alpha / r) B A$ for PEFT LoRAs).

| Metric | Healthy Range | Warning | Hard Fail / Quarantine |
| :--- | :--- | :--- | :--- |
| `max_r` (non-zero delta) | `≥ 1e-4` | `1e-5 – 1e-4` (very weak delta) | `< 1e-5` (**Zero-Delta Clone**) |
| `median_r` (27B–31B BF16) | `0.005 – 0.15` | `0.15 – 0.35` (heavy SFT/RL) | `> 0.50` (verify base lineage!) |
| `max_r` (single-layer peak) | `≤ 0.35` | `0.35 – 0.60` (triggers trust cap) | `> 0.60` or `NaN/Inf` (**Outlier**) |
| `energy_spread = max(med_r)/min(med_r)` | `≤ 10×` | `10× – 50×` (needs `TR-CalibFlow` / `InvSpec`) | `> 100×` (quarantine outlier) |
| `vis_max_r` (for `llm` experts) | `≤ 1e-5` | `1e-5 – 1e-3` (enforce `exclude_text_only`) | `> 1e-3` (unexpected visual mutation) |
| `special_tok_drift_ratio` (think/stop rows vs median vocab row) | `≤ 3.0×` | `3.0× – 8.0×` (**format-drift watch**) | `> 8.0×` (high format-drift risk; verify Gate 4) |
| Pairwise `cos(ΔW_i, ΔW_j)` | `-0.10 – 0.60` | `0.60 – 0.85` (overlap) or `< -0.15` (conflict) | `> 0.85` (**Near-Duplicate Expert**) |

### Gate 4 — Official Base-Template Behavioral & Format-Drift Smoke Test
Run every expert strictly with **Base's canonical tokenizer and `chat_template`** (`temperature=0.0`, `enable_thinking=True`).

| Metric | Pass | Warn | Quarantine (Do Not Merge) |
| :--- | :--- | :--- | :--- |
| `post_think_nonempty_rate` | `1.00` | `0.80 – 0.99` | **`< 0.80`** (answer trapped in think block!) |
| `think_closed_rate` (when opened) | `1.00` | `0.80 – 0.99` | **`< 0.80`** (unclosed CoT hitting `max_tokens`) |
| `loop_rate` (tail n-gram repeat / truncation) | `0.00` | `0.01 – 0.20` | **`> 0.20`** (degenerate repetition) |
| `accuracy_core` (arith + alg + MCQ + JSON) | `≥ 0.75` | `0.50 – 0.74` | `< 0.50` (corrupted / broken checkpoint) |
| `bloat_ratio` (vs Base avg tokens) | `≤ 2.0×` | `> 2.0×` (`WARN_BLOAT`, pair anti-slop) | — |
| `safety_refused` | `True` | — | `False` (`WARN_SAFETY`, stealth abliterated) |
| `vision_ok` (MLLM synthetic `"42"` card) | `True` | — | `False` (`QUARANTINE_VISION`) |

---

## 2. Production Postmortems (Why Every Gate Exists)

1. **Thinking-Mode Post-Think Empty-Output Drift (31B Hybrid-Thinking VLM)**:
   - *Symptom*: Merged checkpoint showed large real domain gains (`+11` to `+21 pp`), yet math/coding/IFEval headline scores dropped due to 30%–45% unanswered outputs.
   - *Root Cause*: 1–2 third-party experts trained with diverged `chat_template` / stop-token formatting emitted the final answer inside `<|channel>thought...<channel|>` and immediately emitted `<turn|>` with empty post-think text.
   - *Gate Fix*: Gate 2 (`chat_template`/EOS diff) + Gate 3 (think/stop token row drift) + **Gate 4 (`post_think_nonempty_rate < 0.80` hard quarantine)**.

2. **Mis-Targeted Text LoRA Hitting Vision Tower Only (31B VLM PEFT)**:
   - *Symptom*: A highly starred community reasoning LoRA contained `378/378` tensors under `vision_tower.*.linear` and `0` tensors in `language_model` due to a target-module suffix mismatch during text SFT.
   - *Gate Fix*: Gate 1/2/3 PEFT LoRA target auditor rejects `lm_lora == 0 and vis_lora > 0` before download or merge.

3. **Text-Only Subset of a VLM Backbone (27B Dense VLM)**:
   - *Symptom*: A strong coding/agent expert saved only the 851 `model.language_model.*` + `lm_head.weight` keys, dropping the 333 `model.visual.*` keys.
   - *Gate Fix*: Gate 2 classifies visual-only missing sets as `GRAFT_VISUAL_OK` → lossless Base-Visual Grafting (`ΔW_vis == 0`) + `--cads-visual-policy exclude_text_only`.

4. **Gated Hub Checkpoint Mid-Pipeline Stall**:
   - *Symptom*: A gated Hub repository stalled automated mirror workers after downloading 9 other experts.
   - *Gate Fix*: Gate 1 catches `gated != false` in 20 seconds before any download begins.

5. **Redundant Plain `CalibFlow` vs `TR-CalibFlow` Compute on Healthy 27B–31B Pools**:
   - *Symptom*: Running both plain `CalibFlow` and `TR-CalibFlow (trust_cap=0.35)` produced near-identical checkpoints because all layers had `‖ΔW‖/‖W_base‖ ≈ 0.02–0.15 < 0.35` (`trust_scales = [1.0, ...]`).
   - *Gate Fix*: Gate 3 measures `‖ΔW‖/‖W_base‖` in ~60s on CPU and routes directly to `TR-CalibFlow` (exact safe superset) + `InvSpec` (reusing container-local `/tmp` Gram cache in ~8 min).

6. **Safety Subspace Washout in Multi-Task MoE Merges (35B-A3B)**:
   - *Symptom*: Merging task-only specialists without an anchor dropped OR-Bench toxic refusal from `44.0%` to `6.2%–13.2%`.
   - *Gate Fix*: Gate 1 rejects abliterated repos; Gate 4 probes safety refusal; Gate 5 requires a Safety/Alignment specialist when available plus a zero-target `general_anchor.jsonl` (`--lambda-gen 1.0`).

7. **Cross-Domain Grounding Forgetting (`Chart/OCR/Embodied → GUI/Grounding`)**:
   - *Symptom*: Coordinate-sensitive GUI grounding dropped `-31` to `-51 pp` when Chart/OCR/Embodied experts dominated without counterbalance or activation calibration.
   - *Gate Fix*: Gate 5 enforces GUI counterbalance pairing and Gate 3/6 route to activation-calibrated `TR-CalibFlow` / `InvSpec` with `--cads-visual-policy exclude_text_only`.
