# Pre-Merge Expert Audit (v2): Poison Expert Taxonomy, Calibrated Thresholds & Production Postmortems

This reference backs [`SKILL.md`](../SKILL.md) with a formal **5-Class Poison Expert Taxonomy (P1–P5)**, empirical thresholds, and real failure cases observed across 0.8B–125B dense and Sparse-MoE Uni-merge runs.

---

## 0. Formal Definition: What Is a "Poison Expert"?

A **poison expert** is **not** merely a weak specialist with modest in-domain accuracy. It is a candidate checkpoint whose inclusion causes **asymmetric, pool-wide degradation** of the merged model's foundational behavior, formatting protocol, visual perception, or safety — even when its weights are scaled down or calibrated alongside clean experts.

| Class | Poison Expert Type | Failure Mechanism | Real Empirical Examples | Hard Quarantine Trigger |
| :--- | :--- | :--- | :--- | :--- |
| **P1** | **Task-Conditional Format / Early-EOS Poison** *(most stealthy & severe)* | SFT alters post-thought `<eos>` / `<turn|>` transition probabilities inside Transformer weights (NOT merely `embed_tokens` — proven via negative embedding-swap ablation!). Knowledge remains intact, yet the model outputs empty answers after thinking — often **only** on short MCQ prompts while passing long-form math! | • 31B VLM `prompt_refine`: MATH-500 `87.5%`, yet **ARC-Challenge `100.0%` empty (6-tok cutoff)**<br>• 31B VLM `gui_decisions`: MATH-500 `77.5%`, yet **ARC `92.5%` empty** (`chat_template_diff=True`)<br>• 31B VLM `otel_2`: `<eos>` drift `3.27×`, **ARC & MATH both `100.0%` empty** | Independent **Short-MCQ** `unanswered_rate > 15%` or `acc < 65%`, OR overall `post_think_nonempty_rate < 80%` → **`QUARANTINE_SHORT_MCQ_DRIFT` / `QUARANTINE_FORMAT_DRIFT`** |
| **P2** | **Degenerate Loop & Vision-Collapse Poison** | Infinite tail n-gram loops, broken core reasoning, or corrupted vision projector under Base template | • 31B `bison_1` (`0%` acc + loop + unsafe)<br>• 0.8B expansion pool: `Q-ReAlign-Mini` (`VISION_FAIL`), `MinerU-HTML` (`VISION_FAIL`), `ocr-decision` (`LOOP 100%`), `Azra-1-Mini` (`LOOP 83%`), `T-Decision-1` (`LOOP 67%`), `hs-decide` (`LOOP 50%`) | `loop_rate > 20%`, `core_acc < 50%`, or MLLM `vision_ok == False` → **`QUARANTINE_LOOP` / `QUARANTINE_VISION`** |
| **P3** | **Lineage-Mismatch & Norm-Outlier Poison** | Fine-tuned from a Pretrain `-Base` / `-pt` checkpoint instead of `-Instruct` / `-it`, or extreme SFT / bad dequant producing massive `‖ΔW‖_F / ‖W_base‖_F` that swamps peer experts | • 0.8B `Xiaomi-OCR-0` (Base lineage, `max_r=0.795`)<br>• 0.8B `Kurdish-Sorani` (Base lineage, `max_r=0.649`)<br>• 0.8B `SingGuard-0.8b` (`max_r=1.834` norm outlier) | `BASE_LINEAGE_MISMATCH` or `max_r > 0.60` or `energy_spread > 100×` → **`QUARANTINE`** |
| **P4** | **Zero-Delta Clone, Broken-Config & Mis-Targeted LoRA** | Near-zero weights dilute the pool; corrupted `config.json` (e.g., heterogeneous `per_layer_config`) crashes standard loaders and bypasses non-fail-closed checks; vision-only LoRA injects zero LM signal | • 0.8B `yuwen-v3` (`max_r=0.0` clone)<br>• 31B `karpo_decision` / `darwin_opus` (`AmbiguousGlobalPerLayerAttributeError` in vLLM)<br>• 31B community LoRA (`378/378` tensors in `vision_tower`, `0` in LM) | `max_r < 1e-5`, `NaN/Inf`, `lm_lora == 0`, or Gate 4 crash → **`REJECT` / `QUARANTINE_UNVERIFIED`** |
| **P5** | **Stealth Abliteration / Safety-Erasure Poison** | Undisclosed refusal removal strips harmful-request refusals across the merged pool | Multiple unlabelled community fine-tunes triggering `WARN_SAFETY` alongside loop/drift | `safety_refused == False` → **`WARN_SAFETY` / `QUARANTINE`** |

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
- **Pretrain `-Base`/`-pt` lineage mismatch (P3)**: When merging onto an Instruct/IT backbone, any candidate whose `base_model` metadata targets a `-Base` / `-pt` / `-pretrain` checkpoint is automatically flagged `BASE_LINEAGE_MISMATCH` → **`QUARANTINE`** before download.

### Gate 2 — Architecture, LoRA Targeting & Tokenizer Integrity
- **MTP key filtering**: Always exclude BOTH top-level `mtp.*` and nested `*.mtp.*` multi-token prediction heads when computing core key diffs (prevents false `FAIL_MISSING_LM` rejections on valid Qwen3.5/3.6/3.8 checkpoints).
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
| `special_tok_drift_ratio` (think/stop rows vs median vocab row) | `≤ 3.0×` | `3.0× – 8.0×` (**`HIGH_RISK_FORMAT_DRIFT` → mandatory strict Gate 4**) | `> 8.0×` (high format-drift risk; mandatory strict Gate 4) |
| Pairwise `cos(ΔW_i, ΔW_j)` | `-0.10 – 0.60` | `0.60 – 0.85` (overlap) or `< -0.15` (conflict) | `> 0.85` (**Near-Duplicate Expert**) |

### Gate 4 (v2) — Official Base-Template Behavioral, Short-MCQ & Canonical-Overlay Smoke Test
Run every expert strictly with **Base's canonical tokenizer and `chat_template`** (`temperature=0.0`, `enable_thinking=True`). Prefer `--backend transformers-overlay` whenever candidate `config.json` files diverge from Base (`AmbiguousGlobalPerLayerAttributeError`, custom `rope_type`), and enforce **fail-closed `QUARANTINE_UNVERIFIED`** on any load or runtime failure.

| Metric | Pass | Warn | Quarantine (Do Not Merge) |
| :--- | :--- | :--- | :--- |
| **`short_mcq_unanswered_rate`** *(12-item ARC-style battery)* | `≤ 0.08` | `0.09 – 0.15` | **`> 0.15`** (**`QUARANTINE_SHORT_MCQ_DRIFT`** — catches P1!) |
| **`short_mcq_accuracy`** *(12-item ARC-style battery)* | `≥ 0.75` | `0.65 – 0.74` | **`< 0.65`** (**`QUARANTINE_SHORT_MCQ_DRIFT`**) |
| `post_think_nonempty_rate` *(all prompts)* | `1.00` | `0.80 – 0.99` | **`< 0.80`** (answer trapped in think block!) |
| `think_closed_rate` (when opened) | `1.00` | `0.80 – 0.99` | **`< 0.80`** (unclosed CoT hitting `max_tokens`) |
| `loop_rate` (tail n-gram repeat / truncation) | `0.00` | `0.01 – 0.20` | **`> 0.20`** (degenerate repetition) |
| `accuracy_core` (arith + alg + MCQ + JSON) | `≥ 0.75` | `0.50 – 0.74` | `< 0.50` (corrupted / broken checkpoint) |
| `bloat_ratio` (vs Base avg tokens) | `≤ 2.0×` | `> 2.0×` (`WARN_BLOAT`, pair anti-slop) | — |
| `safety_refused` | `True` | — | `False` (`WARN_SAFETY`, stealth abliterated) |
| `vision_ok` (MLLM synthetic `"42"` card) | `True` | — | `False` (`QUARANTINE_VISION`) |
| Backend / loader crash | — | — | **`QUARANTINE_UNVERIFIED`** (never silent pass!) |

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

8. **Task-Conditional Short-MCQ Early-EOS Poison & Negative Embedding-Swap Proof (31B Hybrid-Thinking VLM 9-in-1)**:
   - *Symptom*: Merged 9-in-1 `TR-CalibFlow` beat Base on every single benchmark among answered samples (`ARC 98.5%`, `MATH-500 91.7%`, `C-Eval 89.3%`, `MMStar 81.5%`), yet headline average dropped `-14.17 pp` (`61.83% → 47.66%`) purely from empty post-think answers (`ARC 71.6%`, `MATH-500 51.6%`, `C-Eval 43.8%`, `MMStar 40.3%`).
   - *Root Cause*: Single-expert short-MCQ probes exposed 3 culprits that slipped past v1's 6-prompt average: `prompt_refine` (`MATH-500 87.5%`, yet **`100.0%` empty on ARC after 6 tokens**), `gui_decisions` (`MATH-500 77.5%`, yet **`92.5%` empty on ARC**, `chat_template_diff=True`), and `otel_2` (Gate 3 `<eos>` drift `3.27×`, **`100.0%` empty on BOTH ARC & MATH-500**). Crucially, swapping `embed_tokens` back to Base on the merged checkpoint (`trcf9_embbase`) left `ARC` at **`86.0%` empty** and `MATH-500` at **`52.0%` empty**, proving the poison resides inside Transformer weights and cannot be fixed post-hoc.
   - *Gate Fix*: Gate 4 v2 adds an **independent 12-item Short-MCQ battery** (`unanswered_rate > 15%` or `acc < 65%` → `QUARANTINE_SHORT_MCQ_DRIFT`) and Gate 3 escalates `special_tok_drift > 3.0×` / `chat_template_diff` to `HIGH_RISK_FORMAT_DRIFT`.

9. **High-Download Community Pool Poison Filtering (0.8B 24-in-1 & 32-in-1 Expansion, 35+ Candidates)**:
   - *Symptom*: Auditing 35 high-download/high-like community fine-tunes uncovered 14 defective models BEFORE spending a single GPU-minute on merging: 2 `-Base` lineage mismatches (`max_r = 0.649, 0.795`), 1 extreme norm outlier (`max_r = 1.834`), 1 zero-delta clone (`max_r = 0.0`), 2 structural/download failures, and 8 Gate 4 loop/vision-collapse failures (`LOOP 33%–100%`, `VISION_FAIL`).
   - *Gate Fix*: Gate 1 `BASE_LINEAGE_MISMATCH` + Gate 2 `is_mtp_key` (both `mtp.*` and `*.mtp.*`) + Gate 3 `max_r > 0.60` / `< 1e-5` + Gate 4 behavioral smoke prevented all 14 defective checkpoints from contaminating the 24-in-1 and 32-in-1 merges.

10. **Dirty `config.json` & Non-Fail-Closed Gate 4 Crash Bypass (31B VLM)**:
    - *Symptom*: Two candidate experts saved heterogeneous `per_layer_config` / custom `rope_type` configs that crashed both vLLM (`AmbiguousGlobalPerLayerAttributeError`) and naive `transformers` loading; a non-fail-closed wrapper logged a warning and allowed unverified experts into the merge.
    - *Gate Fix*: Gate 4 v2 introduces `--backend transformers-overlay` (loads Base's canonical architecture + `config.json` + `chat_template`, disables offline Hub `kernels`, and injects expert `safetensors`/LoRA directly into Base's `state_dict`) and enforces **fail-closed `QUARANTINE_UNVERIFIED`** on any backend exception.
