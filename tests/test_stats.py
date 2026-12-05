from ragevals.stats import bootstrap_mean, paired_bootstrap_p_value


def test_interval_brackets_the_point_estimate():
    interval = bootstrap_mean([1.0, 0.0, 1.0, 1.0, 0.0, 1.0], iterations=2000)
    assert interval.low <= interval.point <= interval.high


def test_a_constant_sample_has_a_zero_width_interval():
    interval = bootstrap_mean([1.0] * 20, iterations=500)
    assert interval.low == interval.high == 1.0


def test_empty_sample_is_handled():
    assert bootstrap_mean([]).point == 0.0


def test_identical_systems_are_not_significant():
    values = [1.0, 0.0] * 25
    assert paired_bootstrap_p_value(values, values, iterations=2000) == 1.0


def test_a_large_consistent_lift_is_significant():
    baseline = [0.0] * 40 + [1.0] * 10
    variant = [1.0] * 40 + [1.0] * 10
    assert paired_bootstrap_p_value(baseline, variant, iterations=2000) < 0.05


def test_mismatched_lengths_are_rejected():
    import pytest

    with pytest.raises(ValueError):
        paired_bootstrap_p_value([1.0], [1.0, 0.0])
