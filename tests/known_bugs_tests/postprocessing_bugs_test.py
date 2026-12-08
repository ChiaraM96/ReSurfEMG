"""Regression tests for known bugs in ``resurfemg.postprocessing``.

Each test is named after the bug ID in ``bugs.md`` (M = baseline,
D = event_detection, X = features, Q = quality_assessment). The tests
assert the *intended* behaviour, so they fail while the bug is present and
pass once it is fixed. Where ``bugs.md`` lists more than one acceptable
fix, the test accepts each of them.
"""

import inspect
import re
import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.signal

from resurfemg.postprocessing import baseline as bl
from resurfemg.postprocessing import event_detection as evt
from resurfemg.postprocessing import features as feat
from resurfemg.postprocessing import quality_assessment as qa


def _bumps(fs=100, duration_s=20, period_s=4, amp=5.0, offset=1.0):
    """Envelope with a Gaussian breath every period_s; returns (env, peaks)."""
    t = np.arange(fs * duration_s) / fs
    peaks = np.arange(period_s // 2, duration_s, period_s) * fs
    env = np.full(t.shape, offset)
    for peak in peaks:
        env += amp * np.exp(-((t - peak / fs) ** 2) / (2 * 0.3**2))
    return env, peaks


def _pressure_dips(n_samples, dips, fs=100, peep=5.0):
    """PEEP with 1 s cosine-shaped dips; dips = [(centre_idx, depth)]."""
    p = np.full(n_samples, peep)
    idx = np.arange(n_samples)
    for centre, depth in dips:
        mask = np.abs(idx - centre) < fs // 2
        p[mask] -= depth * np.cos(np.pi * (idx[mask] - centre) / fs)
    return p


# ---------------------------------------------------------------------------
# Section M: baseline.py
# ---------------------------------------------------------------------------
def test_m1_moving_baseline_centred_on_block():
    """M1: the window is centred on the block's first sample.

    On a ramp, the 50th percentile of a window centred on the block
    centre equals the block mean. Check against Grasshoff et al. (2021).
    """
    ramp = np.arange(1000, dtype=float)
    result = bl.moving_baseline(
        ramp, window_s=10, step_s=10, set_percentile=50
    )
    for idx in range(100, 900, 10):
        assert result[idx] == pytest.approx(idx + 4.5, abs=0.5)


def test_m2_slopesum_window_length(monkeypatch):
    """M2: the slope-sum window spans window_s on each side."""
    env, _ = _bumps()
    window_s = 200
    lengths = []
    original = np.nanpercentile

    def spy(a, *args, **kwargs):
        lengths.append(len(a))
        return original(a, *args, **kwargs)

    monkeypatch.setattr(np, "nanpercentile", spy)
    bl.slopesum_baseline(env, window_s=window_s, step_s=20, fs=100)
    assert max(lengths) <= window_s + 1


def test_m3_slopesum_omit_nan():
    """M3: omit_nan is not passed on to moving_baseline."""
    env, _ = _bumps()
    env[500:510] = np.nan
    *_, y_baseline_series = bl.slopesum_baseline(
        env, window_s=200, step_s=20, fs=100, omit_nan=True
    )
    assert np.all(np.isfinite(y_baseline_series))


def test_m4_slopesum_augmentation_factor():
    """M4: the 1.2 multiplier is hard-coded."""
    env, _ = _bumps()
    base_1, *_ = bl.slopesum_baseline(
        env, window_s=200, step_s=20, fs=100, augm_factor=1.0
    )
    base_2, *_ = bl.slopesum_baseline(
        env, window_s=200, step_s=20, fs=100, augm_factor=2.0
    )
    np.testing.assert_allclose(base_2, 2 * base_1)


# ---------------------------------------------------------------------------
# Section D: event_detection.py
# ---------------------------------------------------------------------------
def test_d1_find_occluded_breaths_absolute_indices():
    """D1: indices are relative to start_idx."""
    p = _pressure_dips(1500, [(624, 15)])
    peaks = evt.find_occluded_breaths(p, fs=100, peep=5, start_idx=500)
    np.testing.assert_array_equal(peaks, [624])


def test_d2_detect_ventilator_breath_absolute_indices():
    """D2: indices are relative to start_idx."""
    t = np.arange(3000) / 100
    volume = 0.5 * (1 - np.cos(2 * np.pi * t / 3))
    peaks = evt.detect_ventilator_breath(
        volume, start_idx=200, end_idx=len(volume) - 1, width_s=25
    )
    expected, _ = scipy.signal.find_peaks(volume)
    np.testing.assert_allclose(peaks, expected[expected > 200], atol=2)


def _overlapping_peaks_signal():
    """Peaks at 300 and 330 share one baseline crossing on each side."""
    x = -np.ones(700)
    x[100:349] = 1.0
    x[[300, 315, 330]] = [3.0, 2.0, 3.0]
    x[450:551] = 1.0
    x[500] = 3.0
    return x, np.zeros(700)


def test_d3_baseline_crossing_end_beyond_next_peak():
    """D3: the end check compares a bool with the next peak index."""
    x, baseline = _overlapping_peaks_signal()
    _, ends, _, valid_ends, _ = evt.onoffpeak_baseline_crossing(
        x, baseline, [300, 330, 500]
    )
    assert ends[0] > 330
    assert not valid_ends[0]


def test_d4_baseline_crossing_already_invalid_end():
    """D4: `is False` never matches np.bool_, so a second detection is
    invalidated although the conflict is already explained.

    Depends on D3 (which marks the end of peak 0 invalid first).
    """
    x, baseline = _overlapping_peaks_signal()
    _, _, valid_starts, _, _ = evt.onoffpeak_baseline_crossing(
        x, baseline, [300, 330, 500]
    )
    assert valid_starts[1]


def test_d4_numpy_bool_is_not_false():
    """D4: documents the root cause: np.False_ is not False."""
    assert (np.array([False])[0] is False) is False
    source = inspect.getsource(evt.onoffpeak_baseline_crossing)
    source += inspect.getsource(evt.onoffpeak_slope_extrapolation)
    assert "] is False" not in source


def test_d5_baseline_crossing_second_to_last_peak():
    """D5: the end-vs-next-peak check skips the second-to-last peak.

    Depends on D3.
    """
    x, baseline = _overlapping_peaks_signal()
    _, _, _, valid_ends, _ = evt.onoffpeak_baseline_crossing(
        x, baseline, [300, 330]
    )
    assert not valid_ends[0]


def test_d6_baseline_crossing_no_crossing():
    """D6: a peak without any baseline crossing raises IndexError."""
    starts, ends, *_ = evt.onoffpeak_baseline_crossing(
        np.ones(100), np.zeros(100), [50]
    )
    assert starts[0] == 0
    assert ends[0] == 99


def test_d7_slope_extrapolation_zero_derivative():
    """D7: a zero derivative at the chosen extremum divides by zero."""
    signal = np.array(
        [10, 9, 8, 8, 7, 6, *range(7, 21), *range(19, 5, -1)], dtype=float
    )
    peak = int(np.argmax(signal))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        starts, *_ = evt.onoffpeak_slope_extrapolation(signal, 10, [peak], 1)
    assert 0 <= starts[0] <= peak


def test_d8_detect_emg_breaths_threshold_relative_to_baseline():
    """D8: the threshold applies to the raw envelope, not above baseline.

    The prominence uses p75 + p50 (sum), as now documented.
    """
    env, peaks = _bumps(amp=2.0, offset=10.0)
    baseline = np.full(env.shape, 10.0)
    found = evt.detect_emg_breaths(
        env, baseline, threshold=1.0, subtract_baseline=True
    )
    np.testing.assert_allclose(found, peaks, atol=1)
    none = evt.detect_emg_breaths(
        env, baseline, threshold=11.0, subtract_baseline=True
    )
    assert len(none) == 0


def test_d9_find_linked_peaks_keeps_unmatched_positions():
    """D9: dropped peaks lose the link to their signal-1 position.

    Accepts a placeholder (-1 or NaN) per signal-1 peak, or (i, j) pairs.
    """
    result = np.asarray(
        evt.find_linked_peaks([1.0, 5.0, 10.0], [1.01, 10.02], tolerance_s=0.1)
    )
    if result.ndim == 2:
        assert {tuple(pair) for pair in result.tolist()} == {(0, 0), (2, 1)}
    else:
        assert len(result) == 3
        assert result[0] == 0
        assert result[2] == 1
        assert np.isnan(result[1]) or result[1] < 0


def test_d9_find_linked_peaks_one_to_one():
    """D9: two signal-1 peaks can map to the same signal-2 peak."""
    result = np.asarray(
        evt.find_linked_peaks([1.0, 1.05], [1.0, 5.0], tolerance_s=0.5)
    )
    matched = result[:, 1] if result.ndim == 2 else result
    matched = matched[~np.isnan(matched.astype(float))]
    matched = matched[matched >= 0]
    assert len(matched) == len(np.unique(matched))


def test_d9_find_linked_peaks_empty_signal_2():
    """D9: an empty signal_2_t_peaks raises ValueError."""
    evt.find_linked_peaks([1.0, 2.0], [])


def test_d10_neural_expiratory_time_keeps_alignment():
    """D10: breaths without a crossing are dropped."""
    env = np.concatenate([np.linspace(10, 0, 100), np.full(100, 10.0)])
    result = evt.neural_expiratory_time(env, [0, 100], [99, 199])
    assert len(result) == 2


def test_d11_detect_ventilator_breath_no_peaks():
    """D11: no peaks in the first step crashes on an empty percentile."""
    try:
        result = evt.detect_ventilator_breath(np.zeros(1000), 0, 1000, 10)
    except ValueError:
        return
    assert len(result) == 0


def test_d12_find_occluded_breaths_includes_last_sample():
    """D12: the default end_idx = len - 1 excludes the last sample."""
    n = 1000
    p = np.full(n, 5.0)
    k = np.arange(30)
    p[n - 31 : n - 1] = 5 - 15 * np.sin(np.pi / 2 * k / 29)
    peaks = evt.find_occluded_breaths(p, fs=100, peep=5)
    np.testing.assert_array_equal(peaks, [n - 2])


def test_d12_find_occluded_breaths_window_prominence():
    """D12: the prominence uses min(p_vent) over the whole signal."""
    p = _pressure_dips(2000, [(500, 35), (1500, 15)])
    peaks = evt.find_occluded_breaths(
        p, fs=100, peep=5, start_idx=1000, end_idx=2000
    )
    assert len(peaks) == 1


# ---------------------------------------------------------------------------
# Section X: features.py
# ---------------------------------------------------------------------------
@pytest.fixture
def rectified_noise():
    return np.abs(np.random.default_rng(0).normal(0, 1, 40000))


def test_x1_percentile_snr_zero_stretch(rectified_noise):
    """X1: a stretch of zeros makes the whole result NaN."""
    env = rectified_noise.copy()
    env[10000:30000] = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = feat.percentile_snr(env, 2000)
    assert np.isfinite(result)


def test_x1_percentile_snr_excludes_zero_q1(rectified_noise):
    """X1: windows with q1 == 0 are not excluded (q3 / 0 = inf)."""
    env = rectified_noise.copy()
    env[10000:30000] = 0
    env[20000] = 1.0  # q3 > 0, q1 == 0 around this sample
    window = 2000
    series = pd.Series(env).rolling(window, min_periods=1, center=True)
    q1 = series.quantile(0.25).to_numpy()
    q3 = series.quantile(0.75).to_numpy()
    expected = np.nanmedian((q3 / np.where(q1 > 0, q1, np.nan))[q1 > 0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = feat.percentile_snr(env, window)
    assert result == pytest.approx(expected)


def test_x1_percentile_snr_warning_text(rectified_noise):
    """X1: the warning text has missing spaces and says "underestimation"."""
    env = rectified_noise.copy()
    env[10000:30000] = 0
    with pytest.warns(UserWarning) as rec:  # noqa: PT030
        feat.percentile_snr(env, 2000)
    message = str(rec[0].message)
    assert "SNR calculation" in message
    assert "underestimation" not in message


def test_x2_percentile_snr_returns_float(rectified_noise):
    """X2: annotated NDArray, returns a scalar."""
    assert isinstance(feat.percentile_snr(rectified_noise, 2000), float)


def test_x3_pseudo_slope_peak_at_first_sample():
    """X3: a peak at the first sample divides by zero."""
    env = np.array([5.0, 4, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = feat.pseudo_slope(env, [0], [11], smoothing=False)
    assert np.all(np.isfinite(result))


def test_x3_pseudo_slope_height_from_onset():
    """X3: the height is measured from zero, not from the onset value."""
    env = np.array([2.0, 3, 4, 5, 4, 3, 2])
    result = feat.pseudo_slope(env, [0], [7], smoothing=False)
    assert result[0] == pytest.approx((5 - 2) / 3)


def test_x4_time_to_peak_percentage():
    """X4: percent_times is a fraction (0-1), not a percentage.

    bugs.md allows either multiplying by 100 or renaming; this test
    assumes the percentage. Delete it if the fraction is kept.
    """
    env = np.concatenate([np.linspace(0, 1, 50), np.linspace(1, 0, 50)])
    _, percent_times = feat.time_to_peak(env, [0], [100])
    assert percent_times[0] > 1


def test_x5_area_under_baseline_optional_baseline():
    """X5: baseline is required although None is handled."""
    parameter = inspect.signature(feat.area_under_baseline).parameters[
        "baseline"
    ]
    assert parameter.default is None


def test_x6_respiratory_rate_single_breath():
    """X6: fewer than 2 breaths crash or give NaN with a warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        try:
            rr, _ = feat.respiratory_rate([100], 100)
        except ValueError:
            return
    assert np.isnan(rr)


def test_x6_respiratory_rate_low_rate_outliers():
    """X6: low-rate outliers (missed breaths) are kept."""
    breaths = np.array([0, 300, 600, 900, 1500, 1800, 2100, 2400]) + 100
    rr, rr_b2b = feat.respiratory_rate(breaths, 100)
    assert np.isnan(rr_b2b[3])
    assert rr == pytest.approx(20)


def test_x7_area_under_baseline_warning_text():
    """X7: the warning is missing a space and gives the list position."""
    env, peaks = _bumps()
    env[peaks[1] + 20] = 0.0  # dips below the 1.0 baseline
    with pytest.warns(UserWarning) as rec:  # noqa: PT030
        feat.area_under_baseline(
            env,
            100,
            peaks,
            peaks - 100,
            peaks + 100,
            aub_window_s=500,
            baseline=np.full(env.shape, 1.0),
        )
    message = str(rec[0].message)
    assert not re.search(r"idx\d", message)
    assert str(peaks[1]) in message


def test_x7_time_product_warning_text():
    """X7: the warning is missing a space ("peak idx3")."""
    env, peaks = _bumps()
    env[peaks[1] + 20] = 0.0
    with pytest.warns(UserWarning) as rec:  # noqa: PT030
        feat.time_product(
            env, 100, peaks - 100, peaks + 100, np.full(env.shape, 1.0)
        )
    assert not re.search(r"idx\d", str(rec[0].message))


# ---------------------------------------------------------------------------
# Section Q: quality_assessment.py
# ---------------------------------------------------------------------------
def _bell_inputs():
    env, peaks = _bumps()
    starts, ends = peaks - 100, peaks + 100
    time_products = feat.time_product(env, 100, starts, ends)
    return env, peaks, starts, ends, time_products


def test_q1_bell_curve_skipped_peak_is_invalid():
    """Q1: skipped peaks keep error 0 and are reported as valid."""
    env, peaks, starts, ends, time_products = _bell_inputs()
    env[peaks[0]] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        valid, _, percentage, _, params = qa.evaluate_bell_curve_error(
            peaks, starts, ends, env, 100, time_products
        )
    assert not valid[0]
    assert np.isnan(percentage[0])
    assert np.all(np.isnan(params[0]))


def test_q2_percentage_under_baseline_uses_ref_signal():
    """Q2: ref_signal is ignored."""
    env, peaks = _bumps()
    ref_signal = env - 10
    aub_window = 500
    _, _, y_refs = qa.percentage_under_baseline(
        env,
        100,
        peaks,
        peaks - 100,
        peaks + 100,
        np.full(env.shape, 1.2),
        aub_window_s=aub_window,
        ref_signal=ref_signal,
    )
    expected = [
        ref_signal[max(0, p - aub_window) : p + aub_window].min()
        for p in peaks
    ]
    np.testing.assert_allclose(y_refs, expected)


def test_q3_bell_curve_value_error_is_caught():
    """Q3: only RuntimeError is caught; curve_fit can raise ValueError.

    Here the peak's data window is empty (start/end at the signal end).
    """
    env, peaks, starts, ends, time_products = _bell_inputs()
    starts[-1] = ends[-1] = len(env)
    peaks[-1] = len(env) - 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        valid, *_ = qa.evaluate_bell_curve_error(
            peaks, starts, ends, env, 100, time_products
        )
    assert not valid[-1]


def test_q3_bell_curve_uses_warnings(capsys):
    """Q3: skipped peaks are reported with print, not warnings.warn."""
    env, peaks, starts, ends, time_products = _bell_inputs()
    env[peaks[0]] = np.nan
    with pytest.warns(UserWarning):  # noqa: PT030
        qa.evaluate_bell_curve_error(
            peaks, starts, ends, env, 100, time_products
        )
    assert capsys.readouterr().out == ""


def test_q4_pocc_quality_sampling_rate():
    """Q4: thresholds are per sample, so they depend on the rate."""
    assert "fs" in inspect.signature(qa.pocc_quality).parameters


def test_q4_pocc_quality_short_upslope():
    """Q4: an empty upslope (end <= peak + 1) crashes on np.percentile."""
    valid, _ = qa.pocc_quality(np.arange(100.0), [10], [11], [1.0])
    assert not valid[0]


def test_q5_non_consecutive_manoeuvres_order_and_list_input():
    """Q5: np.equal is used as a logical AND.

    np.equal(a < v, v < b) is a symmetric "between" test, so it also
    works for unsorted manoeuvres; this test documents the expected
    behaviour for sorted, reversed and list input.
    """
    breaths = [300]
    sorted_result = qa.detect_non_consecutive_manoeuvres(breaths, [100, 500])
    reversed_result = qa.detect_non_consecutive_manoeuvres(breaths, [500, 100])
    np.testing.assert_array_equal(sorted_result, [True, True])
    np.testing.assert_array_equal(reversed_result, [True, True])
    consecutive = qa.detect_non_consecutive_manoeuvres([50], [100, 500])
    np.testing.assert_array_equal(consecutive, [True, False])


def test_q6_snr_pseudo_zero_baseline():
    """Q6: a zero baseline gives inf."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = qa.snr_pseudo(np.ones(100), [50], np.zeros(100), 10)
    assert not np.any(np.isinf(result))


def test_q7_interpeak_dist_short_input():
    """Q7: fewer than 2 peaks give NaN with a RuntimeWarning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        try:
            result = qa.interpeak_dist([100], [50, 150])
        except ValueError:
            return
    assert type(result) is bool
