import numpy as np
import pandas as pd
import pytest

from silent_rag.eval import report as R


def table(seeds=(0, 1, 2), trials=10):
    """A good detector `a` and a useless one `b`, one harmful failure and one control."""
    rng = np.random.default_rng(0)
    rows = []
    for seed in seeds:
        for t in range(trials):
            for failure, sev, harm, drop in [("clean", 0.0, False, 0.0), ("F1_x", 0.5, True, 0.05),
                                             ("H_y", 1.0, False, 0.0)]:
                # b's score depends only on the window, so it can't tell the conditions apart
                same = float(np.random.default_rng([seed, t]).normal())
                for det in ("a", "b"):
                    score = rng.normal(4.0 if failure == "F1_x" else 0.0) if det == "a" else same
                    rows.append(dict(run_id="r1", dataset="nfcorpus", model="m", model_revision="x" * 40,
                                     failure=failure, expected_harmful=harm, severity=sev, seed=seed, trial=t,
                                     window_size=100, detector=det, score=score, ndcg_drop=drop,
                                     p_value=0.01 if drop > 0 else 0.5, harmful=drop > 0,
                                     cost_s=0.0, cost_usd=0.0))
    return pd.DataFrame(rows)


def test_harmful_is_recomputed_for_each_min_drop():
    df = table()
    assert R.relabel(df, 0.02).harmful.sum() == len(df[df.failure == "F1_x"])
    assert R.relabel(df, 0.06).harmful.sum() == 0


def test_auroc_separates_a_good_detector_from_a_useless_one():
    a = R.auroc_table(R.relabel(table(trials=40), 0.02), n_boot=200).set_index("detector")
    assert a.loc["a", "auroc"] > 0.9 and a.loc["a", "lo"] <= a.loc["a", "auroc"] <= a.loc["a", "hi"]
    assert a.loc["b", "auroc"] == 0.5


def test_one_seed_gives_auroc_without_a_ci():
    a = R.auroc_table(R.relabel(table(seeds=(0,)), 0.02), n_boot=50)
    assert a.auroc.notna().all() and a.lo.isna().all()


def test_no_harmful_windows_leaves_a_gap_not_an_error():
    a = R.auroc_table(R.relabel(table(), 0.06), n_boot=50)
    assert a.auroc.isna().all()


def test_false_alarms_on_controls_near_the_clean_rate():
    t = R.alarm_table(R.relabel(table(trials=40), 0.02)).set_index("detector")
    assert t.loc["a", "false alarms: H_y"] < 0.2
    assert t.loc["a", "earliest: F1_x"] == 0.5


def test_report_has_every_section():
    text = R.report(table(), min_drops=(0.02,), n_boot=50)
    for part in ("# Results: run r1", "## Cost per check", "## min_drop 0.02", "How often", "AUROC", "False alarms"):
        assert part in text


def test_report_refuses_mixed_runs():
    df = table()
    df.loc[df.index[:5], "run_id"] = "r2"
    with pytest.raises(SystemExit, match="one run per report"):
        R.report(df)


def test_cost_table_counts_unknown_times():
    df = table()
    df.loc[df.detector.eq("b"), "cost_s"] = 0.002
    df.loc[df.index[df.detector.eq("b")][:3], "cost_s"] = np.nan
    t = R.cost_table(df).set_index("detector")
    assert t.loc["b", "median ms"] == pytest.approx(2.0) and t.loc["b", "unknown"] == 3
    assert t.loc["a", "unknown"] == 0


def test_false_alarms_are_out_of_seed_and_show_the_worst_seed():
    # seed 2's clean scores sit higher (an unlucky reference window): in-sample its
    # windows would share one 95th percentile with the others and look like 5%
    df = R.relabel(table(seeds=(0, 1, 2, 3), trials=40), 0.02)
    df.loc[df.detector.eq("a") & df.seed.eq(2) & df.failure.isin(["clean", "H_y"]), "score"] += 2.0
    t = R.alarm_table(df).set_index("detector")
    assert t.loc["a", "worst seed: clean"] > 0.5
    assert t.loc["a", "false alarms: clean"] < t.loc["a", "worst seed: clean"]
    assert t.loc["a", "worst seed: H_y"] > 0.5
    assert t.loc["a", "earliest: F1_x"] == 0.5


def test_a_seed_is_never_scored_against_its_own_windows():
    from silent_rag.eval import thresholds

    df = table(seeds=(0, 1), trials=20)
    lines = thresholds.out_of_seed_thresholds(df)
    clean = df[df.failure.eq("clean") & df.detector.eq("a")]
    assert lines[("a", 0)] == pytest.approx(np.quantile(clean[clean.seed == 1].score, 0.95))


def test_one_seed_report_says_false_alarms_need_more_seeds():
    text = R.report(table(seeds=(0,)), min_drops=(0.02,), n_boot=50)
    assert "Needs two or more seeds" in text


def test_a_detector_that_scores_zero_never_alarms():
    # like re_embed on the topic shift and F2: exactly 0 everywhere, so the threshold is 0
    # and no window is above it
    df = R.relabel(table(seeds=(0, 1, 2), trials=20), 0.02)
    df = pd.concat([df, df[df.detector.eq("a")].assign(detector="zero", score=0.0)], ignore_index=True)
    t = R.alarm_table(df).set_index("detector")
    assert t.loc["zero", "false alarms: clean"] == 0 and t.loc["zero", "false alarms: H_y"] == 0
    assert t.loc["zero", "worst seed: H_y"] == 0
    assert t.loc["zero", "earliest: F1_x"] is None or np.isnan(t.loc["zero", "earliest: F1_x"])


def test_detection_table_gives_one_rate_per_severity_and_the_harmful_count():
    d = R.relabel(table(), 0.02)
    t = R.detection_table(d, "F1_x")
    assert list(t.columns) == ["detector", "0.5"]
    rates = t.set_index("detector")["0.5"]
    assert rates["a"] > 0.9 and rates["b"] < 0.5
    assert rates["harmful windows"] == 30


def test_detection_table_leaves_a_gap_where_nothing_was_harmful():
    d = R.relabel(table(), 0.10)  # every F1_x drop is 0.05, so no window is harmful
    t = R.detection_table(d, "F1_x")
    assert t.set_index("detector").loc["a", "0.5"] != t.set_index("detector").loc["a", "0.5"]  # NaN
    assert t.set_index("detector").loc["harmful windows", "0.5"] == 0


def test_report_lists_detection_by_severity():
    text = R.report(table(), min_drops=(0.02,), n_boot=50)
    assert "Harmful windows detected, by severity" in text and "\nF1_x\n" in text


def test_control_alarm_table_splits_false_alarms_by_severity():
    d = R.relabel(table(), 0.02)
    t = R.control_alarm_table(d, "H_y").set_index("detector")
    assert list(t.columns) == ["1"]
    assert t.loc["windows", "1"] == 30
    # neither detector separates the control from clean, so both sit near the clean rate
    assert t.loc["a", "1"] < 0.3 and t.loc["b", "1"] < 0.3


def test_control_alarm_table_leaves_out_harmful_windows_of_a_control():
    d = R.relabel(table(), 0.02)
    d.loc[d.failure.eq("H_y") & d.trial.eq(0), "harmful"] = True
    t = R.control_alarm_table(d, "H_y").set_index("detector")
    assert t.loc["windows", "1"] == 27


def test_report_lists_control_false_alarms_by_severity():
    text = R.report(table(), min_drops=(0.02,), n_boot=50)
    assert "False alarms on harmless controls, by severity" in text and "\nH_y\n" in text
