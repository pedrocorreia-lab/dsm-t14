# Review of PR #3 — WS-B: streams, triggers, prequential runner and configs

Reviewer: Pedro (WS-A). Rotation: A reviews B, B reviews C, C reviews A.
Checked on `m6-protocol` (A+B+C merged): `src/utils/` and `experiments/` are identical to `ws-b-runner`; 211 tests pass.

**Verdict: approve after we discuss item 1 (a protocol question, not a code bug). Items 2–7 are small and do not block the merge.**

## What I checked and found correct

- **Test-then-train order** (`src/utils/prequential.py:77-87`): predict → error → learn → trigger.update(error, t) → on_drift(t). This matches CLAUDE.md §3.2 and is covered by `test_order_is_predict_learn_trigger_drift`. X is read-only during the run.
- **Results are written safely**: the run goes to `<run_id>.tmp` and is renamed only at the end, so a crash cannot leave half a run that would later be skipped. An existing run with different settings is refused, not skipped.
- **Memory pass**: `tracemalloc` runs in a separate pass and the predictions are checked to be identical to the timed pass.
- **Streams**: lockstep relabelling keeps P(x) fixed and changes only P(y|x), and it checks that x_t is identical under both concepts. Concept A == concept B is rejected. The sigmoid exponent is clipped (no `OverflowError`). `change_speed > 0` is enforced for RBF.
- **Random trigger**: seeded, exact count, positions drawn once; its seed is the same across variants, so the comparison is paired.

## 1. To discuss before M8: with our model, the SEA 0→2 drift cannot be seen in accuracy

I measured it (seed 1, n = 10 000, `scaling: global`):

| Stream | P(y=1) before → after | Labels that change |
|---|---|---|
| `sea_abrupt` (0→2) | 0.685 → 0.766 | 7.6 % |
| SEA 2→3 (option) | — | 21.2 % |
| `agrawal_abrupt` (0→2) | 0.673 → 0.531 | 51.7 % |

Class 1 is the majority class both before and after the SEA drift, and it becomes even more common afterwards. The baseline mostly predicts the majority class (diagnosed on 16 and 25 Nov), so its accuracy goes *up* after the SEA drift. That explains the drop of 0–0.008 and recovery time of 0 reported in the PR description. The code is correct; the problem is that `sea_abrupt` is the only stream in `mve.yaml`, so the M8 result cannot show any recovery.

Proposal (group decision, to record in `docs/DECISIONS.md` with today's date because M6 has passed): use `agrawal_abrupt` as the main MVE stream (half the labels change and the class prior moves), and either keep SEA 0→2 as a "weak drift" case or switch it to 2→3. The same question applies to `sea_recurring` (H3).

## 2. `--force` deletes the old run before the new one exists

`src/utils/prequential.py:222`: `shutil.rmtree(run_dir)` runs before the stream is built. If the new run crashes, the old result is gone. Suggestion: keep the old folder until the new `.tmp` folder is complete, then delete it and rename the new one.

## 3. `git_dirty` ignores new untracked files

`src/utils/prequential.py:113` uses `--untracked-files=no`. A new `.py` file in `src/proposed/` that was never committed would run with `git_dirty = false`, and the commit hash would not describe the code that ran. Suggestion: also count untracked files under `src/` and `experiments/`.

## 4. Oracle with a delay past the end of the stream never fires, silently

`src/utils/triggers.py:79`: if `d + delay >= n`, the oracle never fires and nothing complains. By rule 8 (fail loudly) this should raise. The trigger does not know `n` today; the runner could check it.

## 5. Random trigger with 0 ADWIN alarms

If the R0/adwin run had 0 alarms, the random run is identical to R0. That is correct behaviour, and `trigger_info.n_firings` records it. Still, WS-C should exclude these runs or flag them so they are not counted as "random = no benefit".

## 6. Elec2 keeps the `date` feature

Features: `date, day, period, nswprice, nswdemand, vicprice, vicdemand, transfer`. `date` only ever increases. With `scaling: warmup` its values go far outside [0, 1], and in any case it encodes time and not the concept. Should we drop it? Group question; please don't decide it inside the code.

## 7. Small things

- `--dry-run` shows `[exists]` without checking whether the existing run has the same settings, so a smoke run in the wrong folder looks "done".
- river's ADWIN checks for change only every `clock` samples (`clock=32` by default in river 0.26.1), so detection delays are multiples of about 32. Worth one sentence in the paper's method section.
