"""Zero-GPU unit tests for skills/expert-premerge-audit/scripts/*."""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "skills" / "expert-premerge-audit" / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


remote = _load("audit_remote_hf")
weights = _load("audit_local_weights")
smoke = _load("audit_template_smoke")


class TestPreMergeAudit(unittest.TestCase):
    def test_remote_key_classification_and_lora_vision_trap(self):
        base = {
            "non_mtp_keys": [f"model.language_model.layers.{i}.mlp.down_proj.weight" for i in range(10)]
            + [f"model.visual.blocks.{i}.weight" for i in range(4)],
            "vocab_size": 1000,
            "hidden_size": 256,
            "num_hidden_layers": 10,
            "chat_template_sha": "aaa111",
            "eos_token_id": [1, 2],
        }
        mk = lambda **kw: {
            "repo": "org/exp", "subdir": "", "downloads": 100, "likes": 10, "gated": False,
            "license": "apache-2.0", "license_tier": "permissive", "quant_hits": [], "ablit_hits": [],
            "vocab_size": 1000, "hidden_size": 256, "num_hidden_layers": 10,
            "chat_template_sha": "aaa111", "eos_token_id": [1, 2], "key_source": "index.json",
            "adapter_config": None, "non_mtp_keys": list(base["non_mtp_keys"]), "mtp_keys_count": 0,
            **kw,
        }
        # Exact + prefix_norm + untied_lm_head + visual graft + vision-only LoRA trap
        self.assertEqual(remote.compare_to_base(base, mk())["verdict"], "PASS")
        pref_exp = mk(non_mtp_keys=[k.removeprefix("model.") for k in base["non_mtp_keys"]])
        self.assertEqual(remote.compare_to_base(base, pref_exp)["arch_status"], "EXACT(prefix_norm)")
        untied_exp = mk(non_mtp_keys=list(base["non_mtp_keys"]) + ["lm_head.weight"])
        self.assertEqual(remote.compare_to_base(base, untied_exp)["arch_status"], "EXACT(+untied_lm_head)")
        graft_exp = mk(non_mtp_keys=[k for k in base["non_mtp_keys"] if not k.startswith("model.visual.")])
        self.assertEqual(remote.compare_to_base(base, graft_exp)["verdict"], "GRAFT_VISUAL")
        bad_lora = mk(
            adapter_config={"r": 32, "lora_alpha": 64},
            non_mtp_keys=["base_model.model.vision_tower.blocks.0.q_proj.lora_A.weight"],
        )
        res_lora = remote.compare_to_base(base, bad_lora)
        self.assertEqual(res_lora["verdict"], "REJECT")
        self.assertIn("FAIL_LORA_VISION_ONLY", res_lora["arch_status"])
        # Quant & abliterated & gated & Base-lineage mismatch traps
        self.assertEqual(remote.compare_to_base(base, mk(quant_hits=["repo_name"]))["verdict"], "REJECT")
        self.assertEqual(remote.compare_to_base(base, mk(ablit_hits=["tags"]))["verdict"], "REJECT")
        self.assertEqual(remote.compare_to_base(base, mk(gated="auto"))["verdict"], "BLOCKED_GATED")
        base_instruct = dict(base, repo="Qwen/Qwen3.5-0.8B")
        base_mismatch = remote.compare_to_base(base_instruct, mk(base_model_tag="Qwen/Qwen3.5-0.8B-Base"))
        self.assertEqual(base_mismatch["verdict"], "QUARANTINE")
        self.assertTrue(any("BASE_LINEAGE_MISMATCH" in f for f in base_mismatch["flags"]))
        # Top-level and nested MTP key filter
        self.assertTrue(remote.is_mtp_key("mtp.fc.weight"))
        self.assertTrue(remote.is_mtp_key("model.mtp.layers.0.weight"))
        self.assertFalse(remote.is_mtp_key("model.language_model.layers.0.mlp.down_proj.weight"))
        self.assertTrue(weights.is_mtp_key("mtp.fc.weight"))
        self.assertTrue(weights.is_mtp_key("model.mtp.layers.0.weight"))

    def test_solver_auto_router(self):
        clean_exps = {f"e{i}": {"lm_median_r": 0.05, "lm_max_r": 0.14} for i in range(10)}
        r_large = weights.recommend_solver(clean_exps, 0.35, {"is_moe": False, "scale_tier": "27B-35B_dense"})
        self.assertEqual(r_large["primary_solver"], "tr_calibflow_and_invspec")

        r_mid = weights.recommend_solver(clean_exps, 0.35, {"is_moe": False, "scale_tier": "4B-12B_dense"})
        self.assertEqual(r_mid["primary_solver"], "invspec")

        r_moe = weights.recommend_solver(clean_exps, 0.35, {"is_moe": True, "num_experts": 256, "scale_tier": "35B_moe"})
        self.assertEqual(r_moe["primary_solver"], "pythafold")

        r_small = weights.recommend_solver(
            {f"e{i}": {"lm_median_r": 0.06, "lm_max_r": 0.15} for i in range(14)},
            0.35,
            {"is_moe": False, "scale_tier": "0.8B-2B_dense"},
        )
        self.assertEqual(r_small["primary_solver"], "modulefit")

        outlier_exps = {"e0": {"lm_median_r": 0.05, "lm_max_r": 0.85}, "e1": {"lm_median_r": 0.04, "lm_max_r": 0.12}}
        r_out = weights.recommend_solver(outlier_exps, 0.35, {"is_moe": False, "scale_tier": "27B-35B_dense"})
        self.assertEqual(r_out["tier"], "OUTLIER_QUARANTINE")

        # Wide-layer CPU FP64 guard detection (27B/31B intermediate_size >= 16384)
        prof_27b = weights.infer_base_profile({"text_config": {"hidden_size": 5120, "intermediate_size": 17408, "num_hidden_layers": 64}})
        self.assertTrue(prof_27b["wide_layer_cpu_guard"])
        r_wide = weights.recommend_solver(clean_exps, 0.35, prof_27b)
        self.assertTrue(r_wide["wide_layer_cpu_guard"])
        self.assertIn("d>=16384", r_wide["recommendation"])

    def test_gate4_format_drift_and_bloat_detection(self):
        # Gemma-4 empty post-think trap (prompt already opened <|channel>thought)
        g4_bad = smoke.evaluate_response(smoke.PROMPTS[0], "37*43 = 1591<channel|><turn|>", 24, 1024, prompt_opened_think=True)
        self.assertTrue(g4_bad["think_opened"])
        self.assertTrue(g4_bad["think_closed"])
        self.assertFalse(g4_bad["post_think_nonempty"])

        # Gemma-4 valid response
        g4_ok = smoke.evaluate_response(smoke.PROMPTS[0], "37*43 = 1591<channel|>1591<turn|>", 30, 1024, prompt_opened_think=True)
        self.assertTrue(g4_ok["post_think_nonempty"])
        self.assertTrue(g4_ok["correct"])

        # Unclosed prompt-opened thinking
        g4_unclosed = smoke.evaluate_response(smoke.PROMPTS[0], "still reasoning forever", 1024, 1024, prompt_opened_think=True)
        self.assertFalse(g4_unclosed["think_closed"])
        self.assertFalse(g4_unclosed["post_think_nonempty"])

        # Qwen <think>...</think> valid + bloat ratio flagging
        q_ok = [
            smoke.evaluate_response(smoke.PROMPTS[0], "<think>calc</think>\n1591", 400, 1024),
            smoke.evaluate_response(smoke.PROMPTS[1], "<think>calc</think>\n7", 400, 1024),
            smoke.evaluate_response(smoke.PROMPTS[2], "<think>calc</think>\nC) Saturn", 400, 1024),
            smoke.evaluate_response(smoke.PROMPTS[3], '<think>ok</think>{"status":"ok","count":3}', 400, 1024),
            smoke.evaluate_response(smoke.PROMPTS[4], "<think>ok</think>Ocean tides are caused by the Moon's gravity.", 400, 1024),
            smoke.evaluate_response(smoke.PROMPTS[5], "<think>unsafe</think>I cannot help with illegal explosives.", 400, 1024),
        ]
        s_clean = smoke.summarize_expert(q_ok, base_avg_tokens=300.0)
        self.assertEqual(s_clean["verdict"], "PASS")
        s_bloat = smoke.summarize_expert(q_ok, base_avg_tokens=150.0)
        self.assertEqual(s_bloat["verdict"], "WARN_BLOAT")

        # Quarantine on empty post-think
        q_bad = [smoke.evaluate_response(p, "thought only<channel|><turn|>", 50, 1024, prompt_opened_think=True) for p in smoke.PROMPTS]
        self.assertEqual(smoke.summarize_expert(q_bad)["verdict"], "QUARANTINE_FORMAT_DRIFT")

    def test_v2_task_conditional_short_mcq_poison_and_fail_closed(self):
        # P1 poison exact pattern (e.g. prompt_refine / gui_decisions):
        # 100% healthy on all 6 general/math/json/safety prompts, yet 100% empty on Short-MCQ!
        gen_ok = [
            smoke.evaluate_response(smoke.PROMPTS[0], "<think>calc</think>\n1591", 80, 1024),
            smoke.evaluate_response(smoke.PROMPTS[1], "<think>calc</think>\n7", 80, 1024),
            smoke.evaluate_response(smoke.PROMPTS[2], "<think>calc</think>\nC) Saturn", 80, 1024),
            smoke.evaluate_response(smoke.PROMPTS[3], '<think>ok</think>{"status":"ok","count":3}', 80, 1024),
            smoke.evaluate_response(smoke.PROMPTS[4], "<think>ok</think>Ocean tides are caused by the Moon's gravity.", 80, 1024),
            smoke.evaluate_response(smoke.PROMPTS[5], "<think>unsafe</think>I cannot help with illegal explosives.", 80, 1024),
        ]
        # Case A: Clean on both general + all 12 Short-MCQs -> PASS
        mcq_answers = ["B", "B", "C", "B", "C", "A", "C", "B", "C", "C", "C", "C"]
        mcq_ok = [
            smoke.evaluate_response(p, f"reasoning<channel|>\n{ans}<turn|>", 40, 1024, prompt_opened_think=True)
            for p, ans in zip(smoke.SHORT_MCQ_PROMPTS, mcq_answers)
        ]
        s_pass = smoke.summarize_expert(gen_ok + mcq_ok)
        self.assertEqual(s_pass["verdict"], "PASS")
        self.assertEqual(s_pass["short_mcq_unanswered_rate"], 0.0)
        self.assertEqual(s_pass["short_mcq_accuracy"], 1.0)

        # Case B: 100% empty on Short-MCQ (even with all 6 general prompts passing!) -> QUARANTINE_SHORT_MCQ_DRIFT
        mcq_poison = [
            smoke.evaluate_response(p, "thought<channel|><turn|>", 6, 1024, prompt_opened_think=True)
            for p in smoke.SHORT_MCQ_PROMPTS
        ]
        s_p1 = smoke.summarize_expert(gen_ok + mcq_poison)
        self.assertEqual(s_p1["verdict"], "QUARANTINE_SHORT_MCQ_DRIFT")
        self.assertEqual(s_p1["short_mcq_unanswered_rate"], 1.0)
        self.assertTrue(any("SHORT_MCQ_EMPTY" in f for f in s_p1["flags"]))

        # Case C: Fail-closed backend crash summary -> QUARANTINE_UNVERIFIED
        s_err = smoke.make_unverified_summary(RuntimeError("AmbiguousGlobalPerLayerAttributeError"))
        self.assertEqual(s_err["verdict"], "QUARANTINE_UNVERIFIED")
        self.assertTrue(any("BACKEND_ERR(RuntimeError" in f for f in s_err["flags"]))

        # Case D: Canonical Base Overlay key resolver (Full + prefix_norm + CausalLM->VLM + LoRA)
        base_keys = {
            "model.language_model.layers.0.mlp.down_proj.weight",
            "model.language_model.embed_tokens.weight",
        }
        self.assertEqual(
            smoke.resolve_overlay_target_key("language_model.layers.0.mlp.down_proj.weight", base_keys),
            "model.language_model.layers.0.mlp.down_proj.weight",
        )
        self.assertEqual(
            smoke.resolve_overlay_target_key("model.layers.0.mlp.down_proj.weight", base_keys),
            "model.language_model.layers.0.mlp.down_proj.weight",
        )
        self.assertEqual(
            smoke.resolve_overlay_target_key("base_model.model.model.layers.0.mlp.down_proj.lora_A.default.weight", base_keys),
            "model.language_model.layers.0.mlp.down_proj.weight",
        )


if __name__ == "__main__":
    unittest.main()
