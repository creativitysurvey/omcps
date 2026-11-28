#!/usr/bin/env bash
set -euo pipefail

REPO_OWNER="${REPO_OWNER:-creativitysurvey}"
REPO_NAME="${REPO_NAME:-omcps}"
VISIBILITY="${VISIBILITY:-public}" # public or private

echo "[1/4] Checking gh CLI authentication..."
gh auth status

echo "[2/4] Optionally compiling LaTeX paper if lualatex/pdflatex is available..."
if command -v lualatex >/dev/null 2>&1; then
  (cd paper && lualatex -interaction=nonstopmode omcps_final_paper.tex >/dev/null && lualatex -interaction=nonstopmode omcps_final_paper.tex >/dev/null)     && echo "Compiled paper/omcps_final_paper.pdf"     || echo "Warning: lualatex failed (missing TikZ/PGFPlots locally); continuing with .tex source."
fi

echo "[3/4] Initializing git repository and committing files..."
if [ ! -d .git ]; then
  git init -b main
fi
git add -A
if ! git diff --cached --quiet; then
  git commit -m "Add complete OMCPS paper, experiment code, and measured results"
fi

echo "[4/4] Creating/pushing to https://github.com/${REPO_OWNER}/${REPO_NAME} ..."
if gh repo view "${REPO_OWNER}/${REPO_NAME}" >/dev/null 2>&1; then
  git remote remove origin 2>/dev/null || true
  git remote add origin "https://github.com/${REPO_OWNER}/${REPO_NAME}.git"
  git push -u origin main
else
  gh repo create "${REPO_OWNER}/${REPO_NAME}" --"${VISIBILITY}" --source=. --remote=origin --push
fi

echo "Done: https://github.com/${REPO_OWNER}/${REPO_NAME}"
