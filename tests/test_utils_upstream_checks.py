"""The upstream issues claimed in the supplementary material must reproduce on this machine."""

import pytest

from src.utils import upstream_checks as uc


@pytest.mark.parametrize(
    "check, kwargs",
    [
        (uc.check_agrawal_same_concept, {"n": 2000}),
        (uc.check_rbf_default_no_drift, {"n": 300}),
        (uc.check_conceptdriftstream_overflow, {}),
        (uc.check_swallowed_kwargs, {"n": 300}),
        (uc.check_global_scaling_leak, {}),
        (uc.check_rng_unused, {"n": 300}),
        (uc.check_majority_class, {"n": 3000}),
    ],
)
def test_each_issue_is_confirmed(check, kwargs):
    result = check(**kwargs)
    assert set(result) == {"title", "numbers", "holds"}
    assert result["holds"], result


def test_markdown_table_and_cli(tmp_path, capsys):
    out = tmp_path / "checks.md"
    code = uc.main(["--only", "rng_unused,global_scaling_leak", "--out", str(out)])
    assert code == 0
    text = out.read_text(encoding="utf-8")
    assert text.startswith("# Upstream checks")
    assert "| 1 |" in text and "| 2 |" in text and "| yes |" in text
    with pytest.raises(SystemExit):
        uc.main(["--only", "not_a_check"])


def test_a_check_that_does_not_hold_gives_a_non_zero_exit(monkeypatch):
    fake = {"title": "t", "numbers": {}, "holds": False}
    monkeypatch.setattr(uc, "CHECKS", {"fake": lambda: fake})
    assert uc.main([]) == 1
