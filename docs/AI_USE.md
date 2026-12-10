# AI use log

After each Claude Code session, append 1–3 lines: date, workstream, what Claude Code did.
This feeds the mandatory AI-use statement.

- 2026-11-12 · Step 0 (Pedro) · Claude Code created the repository structure, copied the three
  upstream baseline files unchanged, wrote `src/contracts.py`, `BaselineAdapter`, `make_model()`
  (baseline only), the requirements files and the baseline equivalence test.
- 2026-11-12 to 2026-11-16 · WS-A (Pedro) · Claude Code explained the baseline's rule creation,
  cap and merge logic, proposed the plan, and wrote `InstrumentedSafe`, the responses R0–R4,
  the full `make_model()` and the tests `tests/test_proposed_*.py`. Pedro chose the definition of
  "rule activated", approved the plan and asked for the empty-buffer rule in R3.
- 2026-11-16 · WS-A (Pedro) · Claude Code ran a short check (SEA 0→2, n=4000, forced alarm) and
  reported that the baseline creates a rule on ~90% of samples and predicts the majority class.
  It then diagnosed the cause with read-only scripts (no repository code changed): almost every
  sample updates the class histogram of every rule, so all rules converge to the class prior.
- 2026-11-25 · WS-A (Pedro) · Claude Code reviewed the three pushed branches against the contract,
  made `on_drift(t)` fail loudly when t differs from the model's own sample index (+ test), and ran
  a throw-away integration of A+B+C (pytest, smoke config, analyze) without committing it.
- 2026-11-12 · WS-B (Beatriz) · Claude Code checked the river 0.26.1 signatures, found that
  `ConceptDriftStream(width=1)` overflows and that SEA 0→2 changes only ~7.5% of labels, then wrote
  `src/utils/{streams,triggers,prequential}.py`, `experiments/run_experiments.py`, the
  smoke/mve/full configs and their tests, and ran `smoke.yaml` with the baseline variant.
- 2026-11-25 · WS-B (Beatriz) · Claude Code renamed the R3/R4 config keys to WS-A's names (with a test),
  made the runner refuse to skip a run_id that exists with other settings (smoke vs mve), and ran
  smoke + mve against WS-A's code in a scratch copy (not results) to diagnose the majority-class issue.
- 2026-11-12 · WS-C (Ana) · Claude Code wrote the fake-run generator with hand-computed
  expected values, `src/analysis/{metrics,stats,plots,tables}.py`, `experiments/analyze.py` and
  their tests; metric definitions and edge cases were proposed by Claude Code and approved by Ana.
- 2026-11-27 · WS-A (Pedro) · Claude Code wrote the review of PR #3 (WS-B) with a check of label change and
  class balance per stream, and, after the reviews of PR #1, stopped merges from counting as rule
  activations (+ test) and documented the meaning of the event columns in `_log`.
- 2026-11-27 · WS-B (applied by Pedro, at his request) · Claude Code applied the review of PR #3: --force keeps
  the old run until the new one is complete, git_dirty counts new files in src/ and experiments/,
  the oracle fails loudly past the end of the stream, and --dry-run flags runs with other settings (+ tests).
- 2026-11-27 · WS-C (applied by Pedro, at his request) · Claude Code flagged random runs that never fired
  (`random_never_fired`, left out of the comparisons) and added the H1 table `rule_survival.tex` (+ tests).
- 2026-11-27 · WS-A (Pedro) · Claude Code ran mve.yaml and the new mve_all.yaml (baseline + R0-R4, sea_abrupt,
  5 seeds), ran the analysis, and drafted the M8 progress report from those results.
- 2026-12-01 · Protocol (Pedro) · After the professor's feedback, Claude Code committed the M8 report, compared
  warmup vs global scaling with R0 on seeds 100–104 (values outside [0,1], rule-creation rate, kappa), found that
  Elec2's `date` breaks warmup scaling (added `drop_date` + test), and drafted the Phase 1 decisions; the group decides.
- 2026-12-01 · Protocol (Pedro) · Claude Code applied the Phase 1 amendments (elec2 keeps `date` in the global
  reference, `--out` folders named by scaling) and ran the Phase 2 step-0 diagnostics: rule-creation branches,
  a two-Gaussian sanity check and a reproduction of the upstream Safe results (scripts in paper/supplementary/diagnostics/).
- 2026-12-01 · WS-B (applied by Pedro, at his request) · Claude Code added the Gaussian-cluster streams
  `gaussian_{abrupt,gradual,recurring}` (+ tests) and ran the Phase 2 exploration on seeds 100-104: max_rules sweep on
  SEA/Agrawal, generator grid and drop/recovery on the Gaussian streams (paper/supplementary/diagnostics/).
- 2026-12-01 · WS-B + Protocol (Pedro) · Claude Code added `gaussian_shift_{abrupt,gradual,recurring}` (groups move to
  the other diagonal; + tests), set `gaussian_*` to 2 groups, compared R0-R4 with ADWIN on seeds 100-104 (no tuning)
  and wrote the Phase 2 decisions (criterion, main streams, limitation) for the group.
- 2026-12-01 · WS-B + Protocol (Pedro) · Claude Code measured runtimes with --jobs 1, added per-stream `seeds` to the
  runner (+ test), wrote the Phase 4 configs `full_v2*.yaml` (full.yaml kept) with tests, checked them end to end on
  seed 100 in a scratch folder, and added the gaussian_shift note for the paper. Nothing run on seeds 1-10 yet.
- 2026-12-01 · Paper (Pedro) · Claude Code froze the final design and the kappa-based recovery metrics in DECISIONS.md
  before the final runs, wrote paper/supplementary/check_upstream.py (evidence A–H, upstream code read, not executed)
  and upstream_issues.tex (neutral notes S1–S6, reproduction of the reported accuracies with kappa).
- 2026-12-01/02 · Protocol (Pedro, at his request) · Claude Code ran the final experiments (1103 runs, seeds 1-10, none
  dirty, commit 90e03c1), the current analyze.py on every folder and a preliminary kappa summary with the frozen
  definitions (paper/supplementary/diagnostics/prelim_kappa_summary.py); it corrected the run total in DECISIONS.md.
- 2026-12-08 · WS-B (literature, Beatriz + Verónica) · Claude Code checked each reference's DOI on Crossref (plus web search for missing details) and drafted `paper/related_work/` (Related Work section + references.bib, no invented references), and listed in REFERENCES_CHECK.md the claims still to confirm in the full text.
- 2026-12-08 · Coordination (Pedro) · Claude Code checked WS-C's three analysis changes in a scratch merge with
  m6-protocol (312 tests pass; kappa drift metrics match the independent prelim script on 1000/1000 drift rows),
  found no Related Work in the repository yet, and drafted the next tasks per person (message not committed).
- 2026-12-08 · Paper (Pedro, at his request) · Claude Code merged ws-b-runner (Related Work) into m6-protocol, checked
  all 27 DOIs against Crossref and compiled the section with IEEEtran; it moved three `% TODO` comments out of their
  BibTeX entries (bibtex errors) and corrected the §2.4 kappa sentence (a constant classifier has κ = 0).
- 2026-11-27 · WS-C (Ana) · Claude Code reinstalled the environment from the lock file (70 tests
  pass), reviewed PR #1 (WS-A) locally with git, as `gh` is not installed, and ran its tests in a
  scratch export. It wrote `review_PR1_WS-A.md` (not committed, not published) and proposed the M8
  analysis plan; no analysis code was changed.
- 2026-12-01 · WS-C (Ana) · Claude Code implemented the three analysis changes of the frozen protocol
  (kappa-based drop/recovery with "not learned", learning-before vs oracle recovery tables and tests,
  max_rules table), a second fake result set with hand-computed kappa values, and a 50x faster
  `rule_survival`; checked end to end on small real runs of the m6-protocol runner (scratch copy).
- 2026-12-08 · Results (Pedro, at his request) · Claude Code merged ws-c-analysis into m6-protocol (312 tests pass), ran
  the final analysis (results/warmup with the max_rules and timing folders; results/global per-run CSVs) and
  committed it; the tables equal those checked earlier against the independent prelim script.
- 2026-12-08 · WS-C + Docs (Pedro, at his request) · Claude Code made analyze.py finish cleanly (exit 0, per-run CSVs
  only) on a folder with baseline runs only, like results/runs_global (+ test; outputs unchanged), and wrote the
  README: installation, exact commands for every final config and the analysis, and where each result is.
- 2026-12-01 · WS-C (Ana) · Claude Code re-checked PR #1 (WS-A) at `d6905b7` (merge no longer counted as an
  activation): baseline untouched, 70 tests pass in a scratch export; updated `review_PR1_WS-A.md` (not committed).
- 2026-12-08 · WS-C (Ana) · Claude Code proposed the final set of 3 tables + 3 figures from results/warmup,
  wrote `paper/final/results_draft.md` (H1–H3 and R3 with the oracle Wilcoxon–Holm/Friedman results; one extra
  test on pre-drift kappa is labelled as not pre-registered) and adjusted `plots.py` (no alarm ticks when
  triggers are mixed, band clipped to the metric's range) with tests. No definition or parameter was changed.
- 2026-12-09 · WS-B (literature, Beatriz + Verónica) · Claude Code, on branch lit-final, confirmed the missing volumes (SFSC 266, LNCS 5772, Dawid pp. 278–292), checked the ADWIN, κm, Kappa-Temporal, ARF and ParaFIS claims in the full texts and the Lughofer & Angelov 2011, PANFIS and eTS+ claims in the abstracts, corrected two claims, and added ParaFIS after a 2022–2026 search for work that would weaken the novelty claim.
- 2026-12-09 · Integration (Pedro, at his request) · Claude Code reviewed and merged lit-final (Related Work, second
  pass; ParaFIS DOI checked on Crossref, section compiles with IEEEtran) and ws-c-analysis (figure fixes, results
  draft) into m6-protocol (315 tests pass) and regenerated results/warmup/figures (tables unchanged).
- 2026-12-10 · Submission cleanup (Pedro) · Claude Code removed internal team guides, drafts and tool
  settings from the repository, moved superseded configs and analyses to `archive/` folders, updated
  the references to them and the README, and ran the full test suite.
- 2026-12-10 · Final paper check (Pedro) · Claude Code checked the final paper against the code and
  `results/warmup*`, recomputed its numbers from the per-run CSVs, and corrected the .tex (false-alarm
  definition, drift points 3333/6666, Table I streams, R4 seed count, Fig. 3 caption, final figures).
- 2026-12-10 · Final paper (Pedro, after a review by the group) · Claude Code moved the paper to the
  official IEEEtran template, recomputed from `results/warmup/tables/drift_metrics.csv` the per-drift
  values on Shift-recurring, applied the agreed text corrections (recurring drift read per drift, oracle
  runs identical only before the first drift, R1 robustness limited to ADWIN/oracle, Elec2 no-change
  baseline, Table V header), rebuilt the PDF and added the M5 proposal without student numbers.
- 2026-12-10 · Repository fixes (Pedro) · Claude Code pointed the README to the sequential runtime
  results (moved `warmup_timing` back out of the archive), added a clone-with-git note, the MIT notice
  of the vendored baseline, real names instead of "Person A/C", and the honest reference status.
