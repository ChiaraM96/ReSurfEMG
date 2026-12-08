"""Regression tests for known bugs in ``resurfemg.preprocessing``.

Each test is named after the bug ID in ``bugs.md`` (F = filtering,
E = envelope, G = ecg_removal, N = pneumatic). The tests assert the
*intended* behaviour, so they fail while the bug is present and pass once
it is fixed. Where ``bugs.md`` lists more than one acceptable fix, the
test accepts each of them.
"""

import inspect
import warnings

import numpy as np
import pandas as pd
import pytest
import pywt
from scipy import signal, stats

from resurfemg.preprocessing import ecg_removal as ecg_rm
from resurfemg.preprocessing import envelope as evl
from resurfemg.preprocessing import filtering as filt
from resurfemg.preprocessing import pneumatic as pneu

FS = 2048


@pytest.fixture
def white_noise():
    return np.random.default_rng(0).normal(0, 1, 20 * FS)


# ---------------------------------------------------------------------------
# Section F: filtering.py
# ---------------------------------------------------------------------------
def test_f1_power_loss_magnitude(white_noise):
    """F1: the frequency axis is summed together with the PSD.

    A 200 Hz low-pass on white noise at 2048 Hz removes ~80 % of the
    power; the buggy result is ~0 %.
    """
    processed = filt.emg_lowpass_butter(white_noise, 200, FS)
    loss = filt.compute_power_loss(white_noise, FS, processed, FS)
    assert abs(loss) > 50


def test_f2_power_loss_sign(white_noise):
    """F2: the ratio is inverted, so lost power is negative."""
    processed = filt.emg_lowpass_butter(white_noise, 200, FS)
    loss = filt.compute_power_loss(white_noise, FS, processed, FS)
    assert 75 < loss < 90


def test_f3_power_loss_small_segment(white_noise):
    """F3: n_segment <= 0.25 * fs_original raises ValueError."""
    loss = filt.compute_power_loss(
        white_noise, FS, white_noise, FS, n_segment=256
    )
    assert loss == pytest.approx(0, abs=1e-6)


def test_f3_power_loss_overlap_relative_to_segment(white_noise, monkeypatch):
    """F3: noverlap is a fraction of fs_original, not of n_segment."""
    calls = []
    original = signal.welch

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(filt.signal, "welch", spy)
    filt.compute_power_loss(
        white_noise, FS, white_noise, FS, n_segment=1024, percent_overlap=25
    )
    assert all(call["noverlap"] == 256 for call in calls)


def test_f4_power_loss_different_sampling_rates():
    """F4: PSD sums at different rates are not comparable.

    The same band-limited signal at 2048 Hz and decimated to 1024 Hz
    has the same power, so the loss should be ~0 %.
    """
    rng = np.random.default_rng(1)
    original = filt.emg_lowpass_butter(rng.normal(0, 1, 20 * FS), 300, FS)
    decimated = original[::2]
    loss = filt.compute_power_loss(original, FS, decimated, FS // 2)
    assert abs(loss) < 5


@pytest.mark.parametrize(
    ("func", "param"),
    [
        (filt.emg_lowpass_butter, "emg_raw"),
        (filt.emg_highpass_butter, "emg_raw"),
        (filt.notch_filter, "emg_raw"),
        (filt.compute_power_loss, "signal_original"),
    ],
)
def test_f5_type_hints_match_bandpass(func, param):
    """F5: other filters are hinted np.ndarray instead of ArrayLike."""
    reference = inspect.signature(filt.emg_bandpass_butter)
    signature = inspect.signature(func)
    assert (
        signature.parameters[param].annotation
        == reference.parameters["emg_raw"].annotation
    )
    if func is not filt.compute_power_loss:
        assert signature.return_annotation == reference.return_annotation


# ---------------------------------------------------------------------------
# Section E: envelope.py
# ---------------------------------------------------------------------------
def test_e1_rolling_arv_ci_uses_rectified_sem(white_noise):
    """E1: the SEM is computed on the signed signal (CI ~1.68x too wide)."""
    window, alpha = 200, 0.05
    lower, upper = evl.rolling_arv_ci(white_noise, window, alpha=alpha)
    abs_series = pd.Series(np.abs(white_noise))
    sem = (
        abs_series.rolling(window, min_periods=1, center=True).sem().to_numpy()
    )
    expected_width = 2 * stats.t.ppf(1 - alpha / 2, window - 1) * sem
    interior = slice(window, -window)
    np.testing.assert_allclose(
        (upper - lower)[interior], expected_width[interior], rtol=1e-6
    )


def test_e2_full_rolling_rms_returns_ndarray(white_noise):
    """E2: full_rolling_rms returns a pd.Series."""
    result = evl.full_rolling_rms(white_noise, 100)
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float64


def test_e3_naive_rolling_rms_includes_first_sample():
    """E3: the first window skips sample 0."""
    x = np.array([10.0, 0, 0, 0, 0, 0, 0, 0])
    window = 4
    result = evl.naive_rolling_rms(x, window)
    assert result[0] == pytest.approx(np.sqrt(np.mean(x[:window] ** 2)))


def _expected_ci_per_window(values, window, alpha):
    """t-interval of the rolling mean with df = window count - 1."""
    rolling = pd.Series(values).rolling(window, min_periods=1, center=True)
    mean = rolling.mean().to_numpy()
    sem = rolling.sem().to_numpy()
    dof = rolling.count().to_numpy() - 1
    return stats.t.interval(1 - alpha, dof, mean, sem)


def test_e4_rolling_rms_ci_edge_degrees_of_freedom(white_noise):
    """E4: df = window_length - 1 also at the edges."""
    x = white_noise[:1000]
    window, alpha = 6, 0.05
    _, upper = evl.rolling_rms_ci(x, window, alpha=alpha)
    _, expected_upper_ms = _expected_ci_per_window(x**2, window, alpha)
    np.testing.assert_allclose(upper[:3], np.sqrt(expected_upper_ms[:3]))


def test_e4_rolling_arv_ci_edge_degrees_of_freedom(white_noise):
    """E4: df = window_length - 1 also at the edges (ARV).

    Uses the rectified signal for the SEM, so this also depends on E1.
    """
    x = white_noise[:1000]
    window, alpha = 6, 0.05
    _, upper = evl.rolling_arv_ci(x, window, alpha=alpha)
    _, expected_upper = _expected_ci_per_window(np.abs(x), window, alpha)
    np.testing.assert_allclose(upper[:3], expected_upper[:3])


def test_e4_rolling_ci_single_sample_edge_window(white_noise):
    """E4: single-sample edge windows give a NaN SEM."""
    _, upper = evl.rolling_rms_ci(white_noise[:1000], 2)
    assert not np.isnan(upper[0])


def test_e5_rolling_rms_ci_negative_lower_bound(white_noise):
    """E5: a negative lower bound on the mean square gives NaN."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        lower, _ = evl.rolling_rms_ci(white_noise, 5)
    assert not np.any(np.isnan(lower))


def test_e6_naive_rolling_rms_long_recording():
    """E6: cumulative-sum rounding could give a negative difference.

    Note: x**2 >= 0, so the float cumulative sum is non-decreasing and the
    difference cannot become negative. No failing input was found; this
    test guards the behaviour on a long recording with a large offset.
    """
    rng = np.random.default_rng(2)
    x = np.concatenate([1e6 * np.ones(10**6), rng.normal(0, 1e-3, 10**6)])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = evl.naive_rolling_rms(x, 1000)
    assert not np.any(np.isnan(result))


@pytest.mark.parametrize(
    "func",
    [
        evl.full_rolling_rms,
        evl.full_rolling_arv,
        evl.rolling_rms_ci,
        evl.rolling_arv_ci,
    ],
)
def test_e7_envelopes_accept_multichannel(func, white_noise):
    """E7: (n_channels, n_samples) input fails; filters accept it."""
    x = np.vstack([white_noise[:2000], 2 * white_noise[2000:4000]])
    result = func(x, 50)
    expected = [func(row, 50) for row in x]
    if isinstance(result, tuple):
        for bound, expected_bound in zip(
            result, zip(*expected, strict=True), strict=True
        ):
            np.testing.assert_allclose(bound, np.vstack(expected_bound))
    else:
        np.testing.assert_allclose(result, np.vstack(expected))


# ---------------------------------------------------------------------------
# Section G: ecg_removal.py
# ---------------------------------------------------------------------------
def _ecg_like(fs, duration_s, baseline_amp, pulse_amp, seed=0):
    """High, constant envelope baseline plus a pulse every second."""
    rng = np.random.default_rng(seed)
    t = np.arange(fs * duration_s) / fs
    x = baseline_amp * np.sin(2 * np.pi * 200 * t)
    x += rng.normal(0, 0.05 * baseline_amp, t.shape)
    peaks = np.arange(fs // 2, len(t) - fs // 2, fs)
    t_pulse = np.arange(-fs // 20, fs // 20) / fs
    pulse = pulse_amp * np.exp(-(t_pulse**2) / (2 * 0.01**2))
    for peak in peaks:
        x[peak - fs // 20 : peak + fs // 20] += pulse
    return x, peaks


def test_g1_wavelet_denoising_short_recording():
    """G1: recordings shorter than 7.5 s crash in estimate_noise."""
    x = np.random.default_rng(0).normal(0, 1, 5 * FS)
    emg_clean, *_ = ecg_rm.wavelet_denoising(x, [FS, 3 * FS], FS)
    assert emg_clean.shape == x.shape


def test_g2_wavelet_denoising_approximation_level():
    """G2: wav_dec[-1] is the level-1, not the level-n approximation."""
    n = 4
    x = np.random.default_rng(0).normal(0, 1, 10 * FS)
    _, wav_dec, _, _ = ecg_rm.wavelet_denoising(x, [FS], FS, n=n)
    approximation_n = pywt.swt(x, "db2", level=n)[0][0]
    np.testing.assert_allclose(wav_dec[-1], approximation_n)


def test_g3_detect_ecg_peaks_threshold_above_baseline():
    """G3: the height threshold ignores the 1st percentile.

    With a high envelope baseline, every baseline fluctuation passes the
    threshold and up to three "peaks" per second are found.
    """
    fs = 2000
    x, peaks = _ecg_like(fs, 10, baseline_amp=10, pulse_amp=20)
    detected = ecg_rm.detect_ecg_peaks(x, fs, bp_filter=False)
    assert len(detected) == len(peaks)
    np.testing.assert_allclose(detected, peaks, atol=fs // 50)


def test_g4_detect_ecg_peaks_param_name():
    """G4: peak_width_s is in samples."""
    params = inspect.signature(ecg_rm.detect_ecg_peaks).parameters
    assert "peak_width" in params


def test_g4_detect_ecg_peaks_low_sampling_rate():
    """G4: fs // 200 is 0 for fs < 200, which crashes the RMS window."""
    x, _ = _ecg_like(100, 10, baseline_amp=1, pulse_amp=20)
    ecg_rm.detect_ecg_peaks(x, 100, bp_filter=False)


def test_g5_gating_rms_last_sample():
    """G5: a gate reaching the end misses the last sample (method 3)."""
    x = np.random.default_rng(0).normal(0, 1, 1000)
    x[-1] = 1000.0
    gated = ecg_rm.gating(x, [995], gate_width=20, method=3)
    assert gated[-1] != 1000.0


def test_g6_gating_interpolation_stays_between_anchors():
    """G6: the post-gate anchor is one sample too far (overshoot)."""
    x = np.arange(1000, dtype=float)
    peak, width = 500, 20
    gated = ecg_rm.gating(x, [peak], gate_width=width, method=1)
    gate = slice(peak - width // 2 + 1, peak + width // 2 + 1)
    before, after = gate.start - 1, gate.stop
    assert np.all(gated[gate] >= x[before])
    assert np.all(gated[gate] <= x[after])


def test_g6_gating_interpolation_out_of_range_anchor():
    """G6: an out-of-range anchor is replaced by 0.0."""
    x = 100 + np.arange(1000, dtype=float)
    gated = ecg_rm.gating(x, [5], gate_width=20, method=1)
    assert np.all(gated >= 100)


@pytest.mark.parametrize(
    ("peak", "width"),
    [
        (100, 21),  # prior window ends inside the gate
        (15, 20),  # prior window out of range, post window starts inside
    ],
)
def test_g7_gating_prior_mean_windows_exclude_gate(peak, width):
    """G7: the mean windows overlap the gate by one sample."""
    x = np.zeros(1000)
    gated_idxs = peak + np.arange(-width // 2, width // 2) + 1
    x[gated_idxs] = 1000.0
    gated = ecg_rm.gating(x, [peak], gate_width=width, method=2)
    np.testing.assert_allclose(gated[gated_idxs], 0.0)


def test_g8_gating_single_peak_mapping_helper():
    """G8: two nested helpers map gated samples to peaks."""
    nested = {
        const.co_name
        for const in ecg_rm.gating.__code__.co_consts
        if inspect.iscode(const)
    }
    assert (
        not {
            "_find_corresponding_peak",
            "_compute_gate_peak_mapping",
        }
        <= nested
    )


def test_g9_wavelet_denoising_out_of_range_peaks():
    """G9: out-of-range peak indices raise or wrap around."""
    x = np.random.default_rng(0).normal(0, 1, 10 * FS)
    expected, *_ = ecg_rm.wavelet_denoising(x, [FS], FS)
    result, *_ = ecg_rm.wavelet_denoising(x, [-5, FS, len(x) + 10], FS)
    np.testing.assert_allclose(result, expected)


def test_g10_wavelet_denoising_keeps_low_frequencies(white_noise):
    """G10: the SWT approximation band is removed from emg_clean.

    Without ECG, wavelet denoising should keep the 5-30 Hz band. Check
    the intent against Grasshoff's MATLAB original before fixing.
    """
    emg_clean, *_ = ecg_rm.wavelet_denoising(white_noise, [], FS, n=4)
    f, p_raw = signal.welch(white_noise, FS, nperseg=FS)
    _, p_clean = signal.welch(emg_clean, FS, nperseg=FS)
    band = (f >= 5) & (f <= 30)
    assert p_clean[band].sum() / p_raw[band].sum() > 0.8


# ---------------------------------------------------------------------------
# Section N: pneumatic.py
# ---------------------------------------------------------------------------
def _breathing_flow(fs, duration_s=60, offset=0.0, rate_hz=0.25):
    t = np.arange(int(fs * duration_s)) / fs
    flow = 0.5 * np.sin(2 * np.pi * rate_hz * t + 0.1) + offset
    return t, flow


@pytest.mark.parametrize("fs", [50, 110])
def test_n1_last_points_even_kernel(fs):
    """N1: the median-filter kernel int(0.1 * fs) - 1 is even."""
    t, flow = _breathing_flow(fs)
    zc_idxs, _ = pneu.zero_cros_flow(flow)
    volume, *_ = pneu.volume_computation(t, flow, fs, zc_idxs, "Last points")
    assert volume.shape == t.shape


def test_n2_mask_with_flow_offset():
    """N2: with a flow offset no samples pass the mask."""
    fs = 100
    t, flow = _breathing_flow(fs, offset=0.05)
    zc_idxs, _ = pneu.zero_cros_flow(flow)
    volume, *_ = pneu.volume_computation(t, flow, fs, zc_idxs, "Mask")
    assert volume.shape == t.shape


def test_n3_unknown_method():
    """N3: a typo in method fails later with an unrelated error."""
    fs = 100
    t, flow = _breathing_flow(fs)
    zc_idxs, _ = pneu.zero_cros_flow(flow)
    with pytest.raises(ValueError, match="method"):
        pneu.volume_computation(t, flow, fs, zc_idxs, "last point")


def _onsets(flow):
    """Indices where flow goes from negative to positive."""
    return np.nonzero((flow[:-1] < 0) & (flow[1:] > 0))[0] + 1


def test_n4_zero_cros_flow_last_onset():
    """N4: an onset is missed if the recording ends in inspiration."""
    fs = 100
    _, flow = _breathing_flow(fs, duration_s=9.5)
    zc_idxs, _ = pneu.zero_cros_flow(flow)
    np.testing.assert_array_equal(zc_idxs, _onsets(flow))


def test_n5_zero_cros_flow_exact_zero():
    """N5: an exact zero inside a breath splits it into two candidates."""
    fs = 100
    _, flow = _breathing_flow(fs, duration_s=20)
    expected = _onsets(flow)
    flow[expected[1] + 100] = 0.0  # 1 s into the second inspiration
    zc_idxs, _ = pneu.zero_cros_flow(flow)
    # Only check for spurious onsets, so that N4 does not mask this test.
    assert np.all(np.isin(zc_idxs, expected))
