# Supplementary material

| File | What it is |
|---|---|
| `upstream_issues.tex` / `.pdf` | Notes on the reference implementation (S1–S6), neutral and factual, with evidence. Compile with `pdflatex upstream_issues.tex`, or `\input` it into the paper with `\def\supplementaryinput{}` defined first. |
| `check_upstream.py` | Reproduces the evidence for every note (sections A–H). `.\.venv\Scripts\python.exe -m paper.supplementary.check_upstream --out paper/supplementary/check_upstream_output.txt` (add `--upstream DIR` to use an existing clone; otherwise it clones the upstream repository at the commit in `src/baseline/UPSTREAM.md`). About 1 minute. |
| `check_upstream_output.txt` | Output of the last run (river 0.26.1, Python 3.11.5). |
| `diagnostics/` | Exploration on seeds >= 100 (Phases 1–2): scaling check, rule-creation branches, max_rules sweep, Gaussian scenarios. See its README. |
