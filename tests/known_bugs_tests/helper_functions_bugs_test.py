"""Regression tests for known bugs in ``resurfemg.helper_functions``.

Each test is named after the bug ID in ``bugs.md`` (K =
data_classes_quality_assessment, V = visualization). The tests assert the
*intended* behaviour, so they fail while the bug is present and pass once
it is fixed. Where ``bugs.md`` lists more than one acceptable fix, the
test accepts each of them.

The quality-test functions are named ``test_*``; they are accessed through
the module (``dcqa.test_snr``) so pytest does not collect them.
"""

import inspect
import subprocess
import sys
from unittest.mock import patch

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.signal import periodogram

from resurfemg.data_connector.data_classes import TimeSeries
from resurfemg.helper_functions import data_classes_quality_assessment as dcqa
from resurfemg.helper_functions import visualization as vis

FS = 100


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _bumps(duration_s=60, period_s=4, t_offset=0.0):
    """Envelope with a Gaussian breath every period_s; returns (t, env, peaks)."""
    t = t_offset + np.arange(FS * duration_s) / FS
    peaks = np.arange(period_s // 2, duration_s, period_s) * FS
    env = np.ones(t.shape)
    for peak in peaks:
        env += 5 * np.exp(-((t - t[peak]) ** 2) / (2 * 0.3**2))
    return t, env, peaks


def _processed_emg(include_aub=True, t_offset=0.0):
    """TimeSeries with envelope, baseline and a fully detected peak set."""
    t, env, peaks = _bumps(t_offset=t_offset)
    ts = TimeSeries(env, t_data=t, fs=FS)
    ts["env"] = env
    ts["baseline"] = np.full(env.shape, 1.2)
    ts.set_peaks(peak_idxs=peaks, signal=env, peak_set_name="breaths")
    ts.peaks["breaths"].detect_on_offset(baseline=ts["baseline"])
    ts.calculate_time_products("breaths", include_aub=include_aub)
    return ts


def _quality_dfs(peak_set):
    values = pd.DataFrame({"peak_idx": peak_set.peak_df["peak_idx"]})
    return values.copy(), values.copy()


def _full_cutoff(**overrides):
    return {
        **dcqa.CUTOFF_DEFAULTS["tolerant"],
        "aub_window_s": 5 * FS,
        "bell_window_s": 5 * FS,
        **overrides,
    }


# ---------------------------------------------------------------------------
# Section K: data_classes_quality_assessment.py
# ---------------------------------------------------------------------------
def test_k1_module_imports_with_type_checking_annotations():
    """K1: TYPE_CHECKING-only names in eagerly evaluated annotations.

    Imported in a fresh interpreter, so the module is not already cached.
    """
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import resurfemg.helper_functions."
                "data_classes_quality_assessment"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_k2_skip_interpeak_distance():
    """K2: skip key "interpeak_dist" vs "interpeak_distance"."""
    ts = _processed_emg()
    dcqa.test_emg_quality(
        ts, "breaths", skip_tests=["interpeak_distance"], verbose=False
    )
    outcomes = ts.peaks["breaths"].quality_outcomes_df
    assert "interpeak_distance" not in outcomes.columns


def test_k3_relative_aub_without_aub_column():
    """K3: relative_aub needs a peak_df["AUB"] column nothing creates."""
    ts = _processed_emg(include_aub=False)
    dcqa.test_emg_quality(
        ts, "breaths", skip_tests=["interpeak_distance"], verbose=False
    )
    assert "relative_aub" in ts.peaks["breaths"].quality_outcomes_df.columns


def test_k4_aub_window_is_used(monkeypatch):
    """K4: cutoff["aub_window_s"] is required but never used."""
    calls = []
    original = dcqa.qa.percentage_under_baseline

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(dcqa.qa, "percentage_under_baseline", spy)
    ts = _processed_emg()
    dcqa.test_emg_quality(
        ts,
        "breaths",
        cutoff=_full_cutoff(aub_window_s=123),
        skip_tests=["interpeak_distance"],
        verbose=False,
    )
    assert calls[0]["aub_window_s"] == 123


def test_k5_dict_cutoff_requires_bell_window():
    """K5: bell_window_s is not checked and fails later with KeyError."""
    ts = _processed_emg()
    cutoff = _full_cutoff()
    del cutoff["bell_window_s"]
    with pytest.raises((KeyError, ValueError), match="bell_window_s"):
        dcqa.initialize_emg_tests(ts, "breaths", cutoff=cutoff)


def test_k5_dict_cutoff_aub_window_error_message():
    """K5: the AUB-window error names the last loop variable."""
    ts = _processed_emg()
    cutoff = _full_cutoff()
    del cutoff["aub_window_s"]
    with pytest.raises((KeyError, ValueError)) as excinfo:
        dcqa.initialize_emg_tests(ts, "breaths", cutoff=cutoff)
    message = str(excinfo.value)
    assert "aub" in message.lower()
    assert "interpeak" not in message


def test_k5_dict_cutoff_value_types():
    """K5: the float check tested the whole dict instead of each value."""
    ts = _processed_emg()
    with pytest.raises(ValueError):
        dcqa.initialize_emg_tests(
            ts, "breaths", cutoff=_full_cutoff(snr="high")
        )


def test_k5_unknown_cutoff_string():
    """K5: an unknown string (e.g. "Strict") passes through."""
    ts = _processed_emg()
    with pytest.raises(ValueError):
        dcqa.initialize_emg_tests(ts, "breaths", cutoff="Strict")


def _pocc_timeseries():
    ts = TimeSeries(np.zeros(1000), fs=FS)
    ts.set_peaks(peak_idxs=[200, 600], signal=ts["raw"], peak_set_name="Pocc")
    return ts


def test_k6_pocc_strict_differs_from_tolerant():
    """K6: "tolerant" and "strict" give identical cutoffs.

    Delete this test if equal cutoffs are intended (and documented).
    """
    ts = _pocc_timeseries()
    _, tolerant, *_ = dcqa.initialize_pocc_tests(
        ts, "Pocc", "tolerant", None, None
    )
    _, strict, *_ = dcqa.initialize_pocc_tests(
        ts, "Pocc", "strict", None, None
    )
    assert tolerant != strict


def test_k6_pocc_unused_cutoff_key():
    """K6: cutoff["consecutive_poccs"] is set but never used."""
    ts = _pocc_timeseries()
    _, cutoff, *_ = dcqa.initialize_pocc_tests(
        ts, "Pocc", "tolerant", None, None
    )
    assert "consecutive_poccs" not in cutoff


def _linked_pair(native_idxs, linked_idxs):
    native = TimeSeries(np.zeros(1500), fs=FS)
    native.set_peaks(
        peak_idxs=native_idxs, signal=native["raw"], peak_set_name="breaths"
    )
    linked = TimeSeries(np.zeros(1500), fs=FS)
    linked.set_peaks(
        peak_idxs=linked_idxs, signal=linked["raw"], peak_set_name="vent"
    )
    return native, linked


def test_k7_event_timing_with_missing_peak():
    """K7: peaks are paired by position, without linking them first."""
    native, linked = _linked_pair([100, 500, 900], [120, 930])
    native_ps, linked_ps = native.peaks["breaths"], linked.peaks["vent"]
    outcomes, values = _quality_dfs(native_ps)
    outcomes, _ = dcqa.test_event_timing(
        native,
        native_ps,
        linked,
        linked_ps,
        outcomes,
        values,
        {"delta_min": -0.5, "delta_max": 2.0},
    )
    assert outcomes["event_timing"].iloc[0]
    assert outcomes["event_timing"].iloc[2]


def _fraction_detected(ts, cutoff_fraction, parameter_names=None):
    native_ps = ts.peaks["breaths"]
    linked = TimeSeries(np.zeros(10), fs=FS)
    linked.param["rr"] = 15
    outcomes, values = _quality_dfs(native_ps)
    return dcqa.test_fraction_detected_breaths(
        native_ps,
        linked,
        outcomes,
        values,
        len(native_ps),
        {"fraction_emg_breaths": cutoff_fraction},
        parameter_names or {"rr": "rr"},
    )


def test_k8_fraction_detected_breaths_time_offset():
    """K8: the duration is max(t_data), assuming time starts at 0.

    15 breaths in 60 s at 15 /min is a detected fraction of ~1.
    """
    ts = _processed_emg(t_offset=100.0)
    _, values = _fraction_detected(ts, 0.1)
    assert values["detected_fraction"].iloc[0] == pytest.approx(1.0, rel=0.05)


def test_k8_fraction_detected_breaths_inclusive_cutoff():
    """K8: uses > while qa.evaluate_respiratory_rates uses >=."""
    ts = _processed_emg()
    _, values = _fraction_detected(ts, 0.1)
    fraction = values["detected_fraction"].iloc[0]
    outcomes, _ = _fraction_detected(ts, fraction)
    assert outcomes["detected_fraction"].all()


def test_k8_fraction_detected_breaths_missing_rr():
    """K8: a missing rr parameter raises a bare KeyError."""
    ts = _processed_emg()
    with pytest.raises((KeyError, ValueError)) as excinfo:
        _fraction_detected(ts, 0.1, parameter_names={"rr": "missing_rr"})
    message = str(excinfo.value)
    assert "missing_rr" in message
    assert len(message.strip("'\"")) > len("missing_rr")


def test_k9_pocc_upslope_pressure_signal_name(monkeypatch):
    """K9: test_pocc_upslope reads timeseries["raw"] (hard-coded)."""
    calls = []
    original = dcqa.qa.pocc_quality

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(dcqa.qa, "pocc_quality", spy)
    ts = _pocc_timeseries()
    ts["p_filt"] = np.linspace(0, 10, 1000)
    ps = ts.peaks["Pocc"]
    ps.peak_df["end_idx"] = ps.peak_df["peak_idx"] + 50
    ps.peak_df["time_product"] = 1.0
    outcomes, values = _quality_dfs(ps)
    dcqa.test_pocc_upslope(
        ts,
        ps,
        outcomes,
        values,
        {"dP_up_10": 0.0, "dP_up_90": 2.0, "dP_up_90_norm": 0.8},
        {"pressure": "p_filt", "time_product": "time_product"},
    )
    np.testing.assert_array_equal(calls[0]["p_vent_signal"], ts["p_filt"])


def _assert_clean_message(message):
    assert "  " not in message
    assert "evaluaton" not in message


def test_k10_curve_fit_baseline_message():
    """K10: the curve-fit baseline error mentions the AUB."""
    ts = _processed_emg()
    del ts._y_data["baseline"]
    ps = ts.peaks["breaths"]
    outcomes, values = _quality_dfs(ps)
    with pytest.raises(ValueError) as excinfo:
        dcqa.test_curve_fits(
            ts, ps, outcomes, values, _full_cutoff(), {"baseline": "baseline"}
        )
    message = str(excinfo.value)
    assert "curve fit" in message.lower()
    assert "area under" not in message.lower()
    _assert_clean_message(message)


def test_k10_relative_etp_message():
    """K10: the relative-ETP error mentions the curve fit."""
    ts = _processed_emg()
    ps = ts.peaks["breaths"]
    outcomes, _ = _quality_dfs(ps)
    with pytest.raises(ValueError) as excinfo:
        dcqa.test_relative_etp(
            ps, outcomes, _full_cutoff(), {"time_product": "missing"}
        )
    message = str(excinfo.value)
    assert "curve fit" not in message.lower()
    _assert_clean_message(message)


@pytest.mark.parametrize("test_name", ["test_snr", "test_aub"])
def test_k10_baseline_messages(test_name):
    """K10: double spaces and "evaluaton" in error messages."""
    ts = _processed_emg()
    del ts._y_data["baseline"]
    ps = ts.peaks["breaths"]
    outcomes, values = _quality_dfs(ps)
    with pytest.raises(ValueError) as excinfo:
        getattr(dcqa, test_name)(
            ts, ps, outcomes, values, _full_cutoff(), {"baseline": "baseline"}
        )
    _assert_clean_message(str(excinfo.value))


# ---------------------------------------------------------------------------
# Section V: visualization.py
# ---------------------------------------------------------------------------
FS_EMG = 2048


@pytest.fixture
def noise():
    return np.random.default_rng(0).normal(0, 1, 4 * FS_EMG)


@patch("matplotlib.pyplot.show")
def test_v1_power_spectrum_scale_matches_label(mock_show, noise):
    """V1: unscaled |FFT|^2 is labelled as a PSD.

    Accepts either a one-sided PSD comparable to the periodogram, or a
    y-label that does not claim to be a PSD.
    """
    vis.show_power_spectrum(noise, FS_EMG, FS_EMG // 2)
    ax = plt.gca()
    if "PSD" not in ax.get_ylabel():
        return
    _, psd_reference = periodogram(noise, FS_EMG)
    plotted = ax.lines[0].get_ydata()
    ratio = np.median(plotted) / np.median(psd_reference)
    assert 0.5 < ratio < 2


@patch("matplotlib.pyplot.show")
def test_v2_power_spectrum_return_order(mock_show, noise):
    """V2: returns (power, freqs) in fftfreq order, unlike the others."""
    freqs, power = vis.show_power_spectrum(noise, FS_EMG, FS_EMG // 2)
    assert np.all(freqs >= 0)
    assert np.all(np.diff(freqs) > 0)
    assert len(freqs) == len(power)


def test_v3_parameter_names():
    """V3: t_window_s is a frequency (Hz) in one, nperseg in the other."""
    spectrum = inspect.signature(vis.show_power_spectrum).parameters
    welch = inspect.signature(vis.show_psd_welch).parameters
    assert "f_max" in spectrum
    assert "nperseg" in welch


@pytest.mark.parametrize(
    ("func", "args"),
    [
        (vis.show_power_spectrum, (FS_EMG, FS_EMG // 2)),
        (vis.show_psd_welch, (FS_EMG, 256)),
        (vis.show_periodogram, (FS_EMG,)),
    ],
)
def test_v4_plot_into_given_axes_without_show(func, args, noise):
    """V4: always plots into the current figure and calls plt.show()."""
    params = inspect.signature(func).parameters
    assert "ax" in params
    assert "show" in params
    _, ax = plt.subplots()
    with patch("matplotlib.pyplot.show") as mock_show:
        func(noise, *args, ax=ax, show=False)
    mock_show.assert_not_called()
    assert len(ax.lines) == 1
