#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_p0_upgrades.py —— Offline verification suite for P0 NeurIPS/ICLR code upgrades
===================================================================================
Verifies (with zero API calls and no Dafny binary required):
  1. Multi-line invariant extraction across all 406 DafnyBench tasks (100% byte match).
  2. Zero-oracle `make_loop_scaffold` across all 406 `hints_removed` tasks.
  3. Fine-grained Dafny error taxonomy & lexicographic shaped reward ordering.
  4. Explicit temperature pinning in `LLMClient`.
  5. Fixed `iterative_repair` (revises filled slots; never spins on empty proposals).
  6. `best_of_n` independent resampling baseline.
  7. `el_mcts` progressive widening + error localization solves a depth-3 coupled
     8-slot task within Nmax=25 where full-width MCTS (`el_mcts_no_pw`) stalls at depth 1.
  8. Zero-oracle `loop_block` mode performs error-localized Drop + Add + canonical dedup.
  9. Strict UCB ablation (`mcts_uniform`) and frontier refresh with JointPatch.
 10. `evaluate.py` exact sign-test p-value, wall-clock, USD cost, and failure taxonomy.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dafny_engine import DafnyDiagnostic, DafnyResult, classify_diagnostic
from dafnybench import BenchTask, load, make_loop_scaffold, make_scaffold
from evaluate import exact_sign_test_pvalue, paired_compare, summarize_mechanism
from llm_client import LLMClient, LLMResult, Transcript
from runner_bench import (
    canonical_loop_state,
    run_task,
)


# ---------------------------------------------------------------------------
# Deterministic mock verifier & LLM client for unit tests
# ---------------------------------------------------------------------------

class MockLLMClient:
    """Scripted LLM client returning deterministic responses per call."""

    def __init__(self, responses: Sequence[str], model: str = "mock-llm", temperature: float = 0.7):
        self.responses = list(responses)
        self.calls = 0
        self.prompts: List[str] = []
        self.model = model
        self.backend = "mock"
        self.temperature = temperature
        self.fixture = False

    def complete(self, prompt: str, system: str = "", kind: str = "propose") -> LLMResult:
        self.prompts.append(prompt)
        idx = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        txt = self.responses[idx] if self.responses else "{}"
        return LLMResult(
            text=txt, model=self.model, prompt_tokens=100, completion_tokens=50,
            backend=self.backend,
        )


class MockVerifier:
    """Deterministic verifier backed by a custom Python predicate over rendered Dafny source."""

    def __init__(self, judge_fn: Callable[[str], DafnyResult]):
        self.judge_fn = judge_fn
        self.calls = 0

    def verify(self, source: str, timeout_s: float = 60.0, label: str = "mock") -> DafnyResult:
        self.calls += 1
        return self.judge_fn(source)


def _make_8slot_task() -> BenchTask:
    gt = (
        "method Coupled(n: int) returns (r: int)\n"
        "  requires n >= 0\n"
        "  ensures r == n\n"
        "{\n"
        "  var i := 0;\n"
        "  r := 0;\n"
        "  while i < n\n"
        "    invariant s0_ok\n"
        "    invariant s1_ok\n"
        "    invariant s2_ok\n"
        "    invariant s3_ok\n"
        "    invariant s4_ok\n"
        "    invariant s5_ok\n"
        "    invariant s6_ok\n"
        "    invariant s7_ok\n"
        "  {\n"
        "    i := i + 1;\n"
        "    r := r + 1;\n"
        "  }\n"
        "}\n"
    )
    hl = (
        "method Coupled(n: int) returns (r: int)\n"
        "  requires n >= 0\n"
        "  ensures r == n\n"
        "{\n"
        "  var i := 0;\n"
        "  r := 0;\n"
        "  while i < n\n"
        "  {\n"
        "    i := i + 1;\n"
        "    r := r + 1;\n"
        "  }\n"
        "}\n"
    )
    return BenchTask(
        task_id="syn_8slot", test_file="syn_8slot.dfy",
        hintless=hl, ground_truth=gt, n_invariants=8, has_while=True,
    )


def _judge_8slot(src: str) -> DafnyResult:
    """Requires all 8 slots `s0_ok..s7_ok`. Reports exact line numbers of failing slots."""
    lines = src.splitlines()
    errs: List[DafnyDiagnostic] = []
    ok_count = 0
    for idx, ln in enumerate(lines, 1):
        s = ln.strip()
        if s.startswith("invariant "):
            expr = s[len("invariant "):].strip()
            if expr.endswith("_ok"):
                ok_count += 1
            else:
                errs.append(DafnyDiagnostic(
                    file="syn.dfy", line=idx, col=5, kind="Error",
                    message=f"This loop invariant might not be maintained by the loop ({expr})",
                ))
    if not errs and ok_count == 8:
        return DafnyResult(status="verified", verified_count=8, error_count=0, errors=[])
    if ok_count < 8 and not errs:
        errs.append(DafnyDiagnostic(
            file="syn.dfy", line=3, col=3, kind="Error",
            message="A postcondition could not be proved on this return path",
        ))
    return DafnyResult(status="fail", verified_count=ok_count, error_count=len(errs), errors=errs)


class TestP0Upgrades(unittest.TestCase):

    def test_01_multiline_scaffold_all_406_dafnybench(self):
        tasks = load(min_invariants=1)
        self.assertEqual(len(tasks), 406)
        multiline_count = 0
        for t in tasks:
            sc = make_scaffold(t)
            rebuilt, line_map = sc.fill_with_map(sc.reference)
            self.assertEqual(
                rebuilt, t.ground_truth,
                f"Byte mismatch on task {t.task_id}",
            )
            if sc.has_multiline:
                multiline_count += 1
            # Every slot must appear in line_map
            self.assertEqual(set(line_map.values()), set(range(sc.n_slots)))
            # No dangling single-line connectors left behind
            for ref in sc.reference:
                if "\n" not in ref:
                    self.assertFalse(
                        ref.strip().endswith(("&&", "||", "==>", "::")),
                        f"Dangling connector in {t.task_id}: {ref}",
                    )
        self.assertGreaterEqual(multiline_count, 20)

    def test_02_zero_oracle_loop_block_scaffold_all_406(self):
        import re
        tasks = load(min_invariants=1)
        zero_loop_ids = []
        for t in tasks:
            lsc = make_loop_scaffold(t)
            if lsc.n_loops == 0:
                zero_loop_ids.append(t.task_id)
                continue
            # Ensure 100% of ground-truth invariant clauses are stripped (zero-oracle)
            for ln in lsc.template.splitlines():
                self.assertFalse(
                    re.match(r"^\s*invariant\b", ln),
                    f"Leftover invariant line in loop_block template for {t.task_id}: {ln}",
                )
            if t.task_id == "277":
                # Task 277's raw DafnyBench hints_removed left broken multi-line continuations;
                # our clean scrubber must leave none.
                self.assertNotIn("m3[i',j'] == RowColumnProduct(m1, m2, i', j')", lsc.template)
                self.assertIn("decreases m1.Length1 - k", lsc.template)
            clauses = [["0 <= i", "i <= n"] for _ in range(lsc.n_loops)]
            rendered, line_to_clause, loop_lines = lsc.fill_with_map(clauses)
            self.assertEqual(len(loop_lines), lsc.n_loops)
            for k in range(lsc.n_loops):
                self.assertIn((k, 0), line_to_clause.values())
                self.assertIn((k, 1), line_to_clause.values())
            # No leftover marker tags after fill
            self.assertNotIn("@@LOOP_", rendered)
        # Only task 228 has all while loops inside /* ... */ comments
        self.assertEqual(zero_loop_ids, ["228"])

    def test_03_error_taxonomy_and_shaped_reward(self):
        self.assertEqual(classify_diagnostic("rbrace expected"), "syntax")
        self.assertEqual(classify_diagnostic("unresolved identifier: foo"), "type")
        self.assertEqual(classify_diagnostic("This loop invariant might not hold on entry"), "invariant_entry")
        self.assertEqual(classify_diagnostic("This loop invariant might not be maintained by the loop"), "invariant_maint")
        self.assertEqual(classify_diagnostic("A postcondition could not be proved on this return path"), "postcondition")
        self.assertEqual(classify_diagnostic("Verification timed out after 50 seconds"), "timeout")

        r_timeout = DafnyResult(status="unknown", timed_out=True)
        r_syntax = DafnyResult(
            status="fail", verified_count=0, error_count=1,
            errors=[DafnyDiagnostic("a.dfy", 5, 1, "Error", "rbrace expected")],
        )
        r_sem_2err = DafnyResult(
            status="fail", verified_count=1, error_count=2,
            errors=[
                DafnyDiagnostic("a.dfy", 6, 1, "Error", "This loop invariant might not be maintained"),
                DafnyDiagnostic("a.dfy", 2, 1, "Error", "A postcondition could not be proved"),
            ],
        )
        r_sem_1err = DafnyResult(
            status="fail", verified_count=2, error_count=1,
            errors=[DafnyDiagnostic("a.dfy", 6, 1, "Error", "This loop invariant might not be maintained")],
        )
        r_clean = DafnyResult(status="verified", verified_count=3, error_count=0)

        self.assertEqual(r_timeout.shaped_reward(), 0.0)
        self.assertLess(r_timeout.shaped_reward(), r_syntax.shaped_reward())
        self.assertLess(r_syntax.shaped_reward(), r_sem_2err.shaped_reward())
        self.assertLess(r_sem_2err.shaped_reward(), r_sem_1err.shaped_reward())
        self.assertLess(r_sem_1err.shaped_reward(), r_clean.shaped_reward())
        self.assertEqual(r_clean.shaped_reward(), 1.0)
        self.assertEqual(r_syntax.primary_failure_category(), "syntax")
        self.assertEqual(r_sem_1err.primary_failure_category(), "invariant_maint")

    def test_04_llm_client_temperature_pinning(self):
        c_openai = LLMClient(
            backend="openai-compatible", model="deepseek-chat", api_key="test-key",
            base_url="https://api.example.com/v1/chat/completions", temperature=0.7,
        )
        _, body, _ = c_openai._build_request_body("hello", "sys")
        self.assertEqual(body["temperature"], 0.7)
        self.assertEqual(c_openai.describe()["temperature"], 0.7)

        c_anth = LLMClient(
            backend="anthropic", model="claude-3-5-sonnet-latest",
            api_key="test-key", temperature=0.0,
        )
        _, body_a, _ = c_anth._build_request_body("hello", "sys")
        self.assertEqual(body_a["temperature"], 0.0)

        c_default = LLMClient(
            backend="openai-compatible", model="deepseek-chat", api_key="test-key",
            base_url="https://api.example.com/v1/chat/completions", temperature=None,
        )
        _, body_d, _ = c_default._build_request_body("hello", "sys")
        self.assertNotIn("temperature", body_d)

    def test_05_iterative_repair_revises_filled_slots_and_stops_cleanly(self):
        task = _make_8slot_task()
        # Round 1: 2 slots wrong. Round 2: LLM revises those filled slots to correct!
        r1 = json.dumps({
            "0": ["s0_ok", "s0_alt"], "1": ["s1_ok"],
            "2": ["s2_bad"], "3": ["s3_ok"],
            "4": ["s4_ok"], "5": ["s5_bad"],
            "6": ["s6_ok"], "7": ["s7_ok"],
        })
        r2 = json.dumps({
            "0": ["s0_ok"], "1": ["s1_ok"],
            "2": ["s2_ok"], "3": ["s3_ok"],
            "4": ["s4_ok"], "5": ["s5_ok"],
            "6": ["s6_ok"], "7": ["s7_ok"],
        })
        client = MockLLMClient([r1, r2])
        ver = MockVerifier(_judge_8slot)
        res = run_task(task, "iterative_repair", client, ver, nmax=25, lmax=10, mode="oracle_slot")
        self.assertTrue(res.verified)
        self.assertEqual(res.llm_calls, 2)
        self.assertLessEqual(res.verifier_calls, 3)

        # Also verify clean early stopping (no token-burning dead loop when LLM repeats itself)
        stuck_client = MockLLMClient([r1, r1, r1, r1, r1])
        ver2 = MockVerifier(_judge_8slot)
        res2 = run_task(task, "iterative_repair", stuck_client, ver2, nmax=25, lmax=10, mode="oracle_slot")
        self.assertFalse(res2.verified)
        # Must stop after 2 LLM calls (initial + 1 useless repeat), NOT burn all Lmax=10!
        self.assertEqual(res2.llm_calls, 2)

    def test_06_best_of_n_independent_resampling(self):
        task = _make_8slot_task()
        bad1 = json.dumps({str(i): [f"s{i}_bad1"] for i in range(8)})
        bad2 = json.dumps({str(i): [f"s{i}_bad2"] for i in range(8)})
        good = json.dumps({str(i): [f"s{i}_ok"] for i in range(8)})
        client = MockLLMClient([bad1, bad2, good])
        ver = MockVerifier(_judge_8slot)
        res = run_task(task, "best_of_n", client, ver, nmax=25, lmax=5, mode="oracle_slot")
        self.assertTrue(res.verified)
        self.assertEqual(res.llm_calls, 3)
        self.assertEqual(res.verifier_calls, 3)
        # Confirm prompts had NO error feedback
        for p in client.prompts:
            self.assertNotIn("Dafny verifier errors", p)

    def test_07_el_mcts_pw_and_error_loc_beats_full_width_on_depth3_coupled_task(self):
        """On an 8-slot coupled problem requiring 3 simultaneous slot fixes within Nmax=25:
        - `el_mcts_no_pw` (full width) expands 16 depth-1 children and FAILS to reach depth 3.
        - `el_mcts` (PW + Error Localization) localizes slots 2, 5, 7, descends to depth 3,
          and VERIFIES well within Nmax=25 (with zero extra LLM calls!).
        """
        task = _make_8slot_task()
        # Each slot has 3 candidates (16 root single-slot neighbors); slots 2, 5, 7 start wrong
        precomputed = {
            0: ["s0_ok", "s0_w1", "s0_w2"],
            1: ["s1_ok", "s1_w1", "s1_w2"],
            2: ["s2_bad", "s2_w1", "s2_ok"],
            3: ["s3_ok", "s3_w1", "s3_w2"],
            4: ["s4_ok", "s4_w1", "s4_w2"],
            5: ["s5_bad", "s5_ok", "s5_w2"],
            6: ["s6_ok", "s6_w1", "s6_w2"],
            7: ["s7_bad", "s7_w1", "s7_ok"],
        }
        dummy_client = MockLLMClient(["{}"])
        dummy_client.fixture = True

        # Full-width MCTS without progressive widening (and no loc) gets trapped at depth 1
        ver_nopw = MockVerifier(_judge_8slot)
        r_nopw = run_task(
            task, "el_mcts_no_pw", dummy_client, ver_nopw, nmax=16, lmax=0,
            seed=0, precomputed=precomputed, mode="oracle_slot",
        )
        self.assertFalse(r_nopw.verified)
        self.assertEqual(r_nopw.max_tree_depth, 1)

        # EL-MCTS with Progressive Widening + Error Localization descends to depth >= 3 and solves it!
        ver_el = MockVerifier(_judge_8slot)
        r_el = run_task(
            task, "el_mcts", dummy_client, ver_el, nmax=25, lmax=0,
            seed=0, precomputed=precomputed, mode="oracle_slot",
        )
        self.assertTrue(r_el.verified)
        self.assertGreaterEqual(r_el.max_tree_depth, 3)
        self.assertLessEqual(r_el.verifier_calls, 25)

    def test_08_loop_block_zero_oracle_drop_add_and_canonical_dedup(self):
        """Zero-oracle `loop_block` mode: initial set has {A_ok, BAD_maint}, missing B_ok.
        EL-MCTS must Drop `BAD_maint` (error-localized) AND Add `B_ok` to verify!
        """
        task = _make_8slot_task()

        def judge_loop(src: str) -> DafnyResult:
            lines = src.splitlines()
            clauses = []
            errs: List[DafnyDiagnostic] = []
            for ln_no, ln in enumerate(lines, 1):
                s = ln.strip()
                if s.startswith("invariant "):
                    expr = s[len("invariant "):].strip()
                    clauses.append((ln_no, expr))
                    if expr == "BAD_maint":
                        errs.append(DafnyDiagnostic(
                            "t.dfy", ln_no, 5, "Error",
                            "This loop invariant might not be maintained by the loop",
                        ))
            expr_set = {e for _, e in clauses}
            if "A_ok" not in expr_set or "B_ok" not in expr_set:
                errs.append(DafnyDiagnostic(
                    "t.dfy", 3, 3, "Error",
                    "A postcondition could not be proved on this return path",
                ))
            if not errs:
                return DafnyResult(status="verified", verified_count=3, error_count=0)
            vc = sum(1 for x in ("A_ok", "B_ok") if x in expr_set)
            return DafnyResult(status="fail", verified_count=vc, error_count=len(errs), errors=errs)

        init_resp = json.dumps({
            "0": {
                "primary": ["A_ok", "BAD_maint"],
                "alternatives": ["B_ok", "C_noise"],
            }
        })
        client = MockLLMClient([init_resp])
        ver = MockVerifier(judge_loop)
        res = run_task(task, "el_mcts", client, ver, nmax=20, lmax=1, seed=0, mode="loop_block")
        self.assertTrue(res.verified)
        self.assertEqual(res.mode, "loop_block")
        self.assertEqual(set(res.filled), {"A_ok", "B_ok"})
        # Canonical deduplication check
        self.assertEqual(canonical_loop_state([[2, 0, 2]]), canonical_loop_state([[0, 2]]))

    def test_09_mcts_uniform_ablation_and_frontier_refresh(self):
        task = _make_8slot_task()
        # Initial pool cannot solve the task; refinement at step 5 injects the exact JointPatch
        init_resp = json.dumps({
            str(i): [f"s{i}_ok" if i < 5 else f"s{i}_bad", f"s{i}_w1"]
            for i in range(8)
        })
        refine_resp = json.dumps({str(i): [f"s{i}_ok"] for i in range(8)})
        client = MockLLMClient([init_resp, refine_resp])
        ver = MockVerifier(_judge_8slot)
        res = run_task(
            task, "mcts_uniform", client, ver, nmax=25, lmax=3,
            seed=42, mode="oracle_slot", refine_cadence=4,
        )
        self.assertTrue(res.verified)
        self.assertEqual(res.llm_calls, 2)
        self.assertGreaterEqual(res.max_tree_depth, 1)

    def test_10_evaluate_stats_sign_test_and_taxonomy(self):
        # 10 wins, 0 losses -> two-sided exact binomial p = 2 / 2^10 = 0.001953
        self.assertAlmostEqual(exact_sign_test_pvalue(10, 0), 0.001953, places=5)
        self.assertEqual(exact_sign_test_pvalue(0, 0), 1.0)

        rows = []
        for i in range(10):
            rows.append({
                "task_id": f"t{i}", "mechanism": "iterative_repair", "verified": i < 3,
                "outcome": "verified" if i < 3 else "failed",
                "failure_category": "verified" if i < 3 else "invariant_maint",
                "verifier_calls": 4, "llm_calls": 3, "prompt_tokens": 1000,
                "completion_tokens": 200, "wall_s": 2.5, "max_tree_depth": 1,
            })
            rows.append({
                "task_id": f"t{i}", "mechanism": "el_mcts", "verified": i < 9,
                "outcome": "verified" if i < 9 else "failed",
                "failure_category": "verified" if i < 9 else "postcondition",
                "verifier_calls": 12, "llm_calls": 2, "prompt_tokens": 800,
                "completion_tokens": 150, "wall_s": 5.0, "max_tree_depth": 3,
            })
        s_el = summarize_mechanism(
            [r for r in rows if r["mechanism"] == "el_mcts"], price_in=1.0, price_out=4.0,
        )
        self.assertEqual(s_el["VPR_pct"], 90.0)
        self.assertEqual(s_el["mean_wall_s"], 5.0)
        self.assertEqual(s_el["mean_max_depth"], 3.0)
        self.assertEqual(s_el["failure_categories"], {"postcondition": 1})
        self.assertIsNotNone(s_el["mean_usd"])

        pc = paired_compare(rows, "iterative_repair", "el_mcts")
        self.assertEqual(pc["wins_b"], 6)
        self.assertEqual(pc["losses_b"], 0)
        self.assertTrue(pc["ci_excludes_zero"])
        self.assertLess(pc["sign_test_p"], 0.05)

    def test_11_thread_safe_transcript_and_paper_aggregator(self):
        import tempfile
        from concurrent.futures import ThreadPoolExecutor
        from aggregate_paper_tables import build_rq1_and_rq5, build_rq2
        from dafny_engine import DafnyVerifier

        with tempfile.TemporaryDirectory() as td:
            tp = Path(td) / "transcript.jsonl"
            tr = Transcript(str(tp))
            def _write(i: int) -> None:
                tr.record(
                    "propose", f"prompt-{i}",
                    LLMResult(text=f"resp-{i}", model="m", prompt_tokens=10, completion_tokens=5),
                )
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(_write, range(40)))
            lines = [json.loads(l) for l in tp.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(lines), 40)
            self.assertEqual(tr.stats()["calls"], 40)
            self.assertEqual(tr.stats()["total_tokens"], 600)

        v = DafnyVerifier(dafny="/nonexistent/dafny", strict=False, use_cache=False)
        self.assertFalse(v.use_cache)

        mock_rows = []
        for i in range(6):
            for mech, ok in (("iterative_repair", i < 2), ("el_mcts", i < 5), ("mcts_uniform", i < 3)):
                mock_rows.append({
                    "task_id": f"t{i}", "complexity": "high", "mechanism": mech,
                    "verified": ok, "outcome": "verified" if ok else "failed",
                    "failure_category": "verified" if ok else "invariant_maint",
                    "verifier_calls": 10, "llm_calls": 3, "prompt_tokens": 500,
                    "completion_tokens": 200, "wall_s": 2.0, "max_tree_depth": 2,
                })
        rq1_l, rq5_l, rq1_s = build_rq1_and_rq5({"runs": mock_rows})
        rq2_l, rq2_s = build_rq2({"runs": mock_rows})
        self.assertTrue(any("EL-MCTS (Ours)" in l for l in rq1_l))
        self.assertTrue(any("EL-MCTS" in l for l in rq5_l))
        self.assertTrue(any("MCTS-Uniform" in l for l in rq2_l))
        self.assertIn("high", rq1_s["rq1_by_stratum"])
        self.assertIn("el_mcts", rq2_s)


if __name__ == "__main__":
    unittest.main(verbosity=2)
