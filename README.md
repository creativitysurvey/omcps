# Error-Localized Progressive-Widening MCTS (EL-MCTS) for Formal Proof Synthesis

Paper manuscript (LaTeX, compiled PDF, and Word `.docx` draft), zero-oracle & controlled DafnyBench experimental harness, local vLLM runner suite, and measured Dafny 4.11.0 results for **Breaking the Depth Bottleneck: Error-Localized Progressive-Widening MCTS for Verifier-Guided Loop Invariant Synthesis**.

## Headline Measured Results (10,407 Real Dafny 4.11.0 + vLLM Runs)

- **RQ1 Main Comparison (`Qwen/Qwen2.5-Coder-32B-Instruct-AWQ`, `loop_block`, 150 audited tasks × 3 seeds = 450 runs/method):**
  **EL-MCTS achieves 53.3% VPR**, significantly outperforming true revising `Iterative-Repair` (**48.2%**, Δ = **+5.1 pp**, 95% CI `[+0.9, +9.6]`, exact sign-test $p = 0.0275$, W/L/T = `28/13/109`), `Random-Hill-Climb` (**45.3%**), iso-budget `Best-of-N` (**38.2%**, $p = 0.0006$), and `One-Shot` (**29.8%**, $p < 10^{-4}$), while reducing mean tokens by **37.7%** (`4.2k` vs. `6.8k`) and wall-clock latency (`52.6s` vs. `53.8s`).
- **Stratum Breakdown:** EL-MCTS wins across every complexity stratum — Low (**78.2%** vs. 74.7%), Mid (**52.3%** vs. 46.5%), and High (**12.8%** vs. 5.9% IR / 1.0% RHC).
- **RQ2 Strict Single-Variable Ablations (97 audited High tasks × 3 seeds = 1,746 runs):** Removing error localization drops VPR by **-5.2 pp** ($p = 0.0129$); removing progressive widening collapses search depth from **2.61 to 0.99** (-2.4 pp); removing `JointPatch & Drop` drops VPR by -2.1 pp. Replacing Max-Mean UCB (`MCTS-Uniform`, +1.0 pp, $p=0.6291$) or shaped reward (+1.0 pp, $p=1.0000$) shows negligible difference at $N_{\max}=25$.
- **RQ3 Scaling (97 High tasks × 3 seeds = 3,492 runs):** Matches `Iterative-Repair` at $N_{\max}=10$ (10.0%) with **65.0% fewer tokens** (`3.14k` vs. `8.98k`), and overtakes it at $N_{\max}=50$ (**14.8%** vs. 13.4% IR / 10.0% BoN).
- **RQ4 Cross-Model Generalization (4 open-weight models × 97 High tasks × 3 seeds):** Evaluated on `Qwen2.5-Coder-7B/14B/32B-Instruct-AWQ` and `Qwen3-32B-AWQ` (`enable_thinking=false`), cutting tokens by 37–50% across every model and leading at 14B (13.4% vs. 12.0%).

## Repository Layout

- `paper/omcps_final_paper.tex`, `paper/omcps_final_paper.pdf`, & `paper/omcps_final_paper.docx` — Camera-ready style LaTeX source, compiled PDF, and Word `.docx` draft populated with all measured RQ1–RQ5 tables, pgfplots Pareto/scaling curves, and qualitative case studies.
- `paper/references.bib` — 38-entry BibTeX bibliography.
- `code/scripts/dafnybench.py` — Multi-line-safe Dafny invariant extractor (406/406 exact reconstruction) and clean zero-oracle `make_loop_scaffold` (405/405 active while-loop tasks, avoiding `hints_removed` continuation/helper defects).
- `code/scripts/dafny_engine.py` — Thread-safe Dafny 4.11.0 wrapper with 8-category diagnostic taxonomy and lexicographic shaped reward.
- `code/scripts/runner_bench.py` — Unified evaluation engine supporting `loop_block` and `oracle_slot` modes, `el_mcts`, `iterative_repair`, `best_of_n`, `random_hill_climb`, `one_shot`, and strict single-variable ablations (`mcts_uniform`, `el_mcts_no_loc`, `el_mcts_no_pw`, `el_mcts_raw_reward`, `el_mcts_no_joint`).
- `code/scripts/evaluate.py` — Multi-worker paired evaluation runner with Dafny 4.11 ground-truth audit filtering (`--audit-json`), temperature pinning, bootstrap 95% CIs, exact sign-test $p$-values, and failure taxonomy reporting.
- `code/scripts/llm_client.py` — Thread-safe OpenAI/Anthropic/DeepSeek/vLLM client with request/response JSONL transcripts and offline replay.
- `code/scripts/audit_verifiability.py` — Ground-truth Dafny 4.11.0 verifiability auditor (362/377 verified).
- `code/scripts/run_rqs_vllm.sh` & `code/scripts/run_rq4_queue_vllm.sh` — Resumable local vLLM orchestrators for RQ1–RQ4 and multi-model queues.
- `code/scripts/hf_aria2_download.py` — Multi-connection `aria2c` HuggingFace model downloader.
- `code/scripts/aggregate_paper_tables.py` — Aggregates RQ1–RQ5 JSONL/JSON logs into LaTeX tables and pgfplots coordinates.
- `code/scripts/build_paper_docx.py` — Reproducible Word (`.docx`) manuscript builder (300-DPI TikZ/pgfplots & display equations, Pandoc `--citeproc` OMML/numeric citations, and `python-docx` academic styling).
- `code/scripts/test_p0_upgrades.py` — Offline automated verification suite (11 unit tests).
- `results/el_mcts_v2_measured_summary.json` & `results/el_mcts_v2_paper_tables.tex` — Complete measured v2 summary JSON and generated LaTeX table rows.
- `results/measured_results_summary.json` & `paper/experiments_measured.tex` — Legacy v1 harness measurements archive.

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

```bash
# Rebuild Word (.docx) manuscript draft (requires pdflatex, pdftoppm, pandoc, python-docx)
python3 code/scripts/build_paper_docx.py \
  --tex paper/omcps_final_paper.tex \
  --bib paper/references.bib \
  --out paper/omcps_final_paper.docx
```

## Running the Full Local vLLM Suite (RQ1–RQ4)

```bash
export OMCPS_DAFNY=/path/to/dafny
MODEL="Qwen/Qwen2.5-Coder-32B-Instruct-AWQ" MODEL_TAG="qwen25-coder-32b-awq" \
VLLM_URL="http://127.0.0.1:8000/v1/chat/completions" \
WORKERS=24 TIMEOUT=30 SEEDS=3 TEMPERATURE=0.7 \
RQ_LIST="rq1 rq1_oracle rq2 rq3" \
bash code/scripts/run_rqs_vllm.sh

# Aggregate into LaTeX tables + JSON
python3 code/scripts/aggregate_paper_tables.py \
  --root results/vllm_suite --primary-tag qwen25-coder-32b-awq
```

