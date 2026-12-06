# Error-Localized Progressive-Widening MCTS (EL-MCTS) for Formal Proof Synthesis

Paper manuscript, zero-oracle & controlled DafnyBench experimental harness, and test suite for **Breaking the Depth Bottleneck: Error-Localized Progressive-Widening MCTS for Verifier-Guided Loop Invariant Synthesis** (NeurIPS/ICLR v2 refactor of the OMCPS codebase).

## Repository Layout

- `paper/omcps_final_paper.tex` — NeurIPS/ICLR-structured LaTeX manuscript (zero-oracle Loop-Block MDP, EL-MCTS, finite-budget theoretical analysis, and RQ1--RQ5 evaluation protocol with `\tbd` placeholders for upcoming large-scale runs).
- `paper/references.bib` — 38-entry BibTeX bibliography.
- `code/scripts/dafnybench.py` — Multi-line-safe Dafny invariant extractor (406/406 exact reconstruction) and zero-oracle `make_loop_scaffold` (405/405 active while-loop tasks).
- `code/scripts/dafny_engine.py` — Real Dafny 4.11.0 wrapper with 8-category diagnostic taxonomy and lexicographic shaped reward.
- `code/scripts/runner_bench.py` — Unified evaluation engine supporting `loop_block` and `oracle_slot` modes, `el_mcts`, `iterative_repair`, `best_of_n`, `random_hill_climb`, `one_shot`, and strict single-variable ablations (`mcts_uniform`, `el_mcts_no_loc`, `el_mcts_no_pw`, `el_mcts_raw_reward`, `el_mcts_no_joint`).
- `code/scripts/evaluate.py` — Multi-seed paired evaluation runner with temperature pinning, bootstrap 95% CIs, exact sign-test p-values, wall-clock/USD tracking, and failure taxonomy reporting.
- `code/scripts/test_p0_upgrades.py` — Offline automated verification suite (10 unit tests).
- `results/measured_results_summary.json` — Legacy v1 measurements archive.

## Running Offline Verification Tests

```bash
python3 code/scripts/test_p0_upgrades.py
```

## Compiling the Paper

```bash
cd paper
pdflatex omcps_final_paper.tex
bibtex omcps_final_paper
pdflatex omcps_final_paper.tex
pdflatex omcps_final_paper.tex
```

## Running the Experiments (Zero-Oracle Loop-Block Mode)

```bash
cd code/scripts
python3 evaluate.py \
  --mode loop_block --stratum all --limit 150 --seeds 3 \
  --mechanisms one_shot,best_of_n,iterative_repair,random_hill_climb,el_mcts \
  --compare iterative_repair:el_mcts \
  --nmax 25 --lmax 10 --temperature 0.7 \
  --dafny /path/to/dafny
```
