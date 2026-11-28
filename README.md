# Opaque Monte Carlo Proof Synthesis (OMCPS)

Complete paper manuscript, experimental harness, and measured DafnyBench evaluation results for **Opaque Monte Carlo Proof Synthesis: High-Assurance LLM Code Generation via Search-Based Verification**.

## Repository Layout

- `paper/omcps_final_paper.tex` — Complete, self-contained LaTeX manuscript integrating all measured DafnyBench results.
- `paper/references.bib` — BibTeX bibliography.
- `paper/experiments_measured.tex` — Standalone measured experiments section.
- `code/` — Real DafnyBench invariant-synthesis harness (`runner_bench.py`, `evaluate.py`, `dafny_engine.py`, `audit_verifiability.py`, `scaling_table.py`, and dataset).
- `results/measured_results_summary.json` — Machine-readable summary of all measured tables reported in Section 4.
- `deploy_to_github.sh` — One-click script to compile the paper (if TeX is installed), commit all files, and push to `https://github.com/creativitysurvey/omcps` via `gh`.

## Compiling the Paper

```bash
cd paper
lualatex omcps_final_paper.tex
lualatex omcps_final_paper.tex
```

## Running the Experiments

```bash
cd code/scripts
python3 evaluate.py --stratum low --limit 12 --seeds 3 --dafny /path/to/dafny
```
