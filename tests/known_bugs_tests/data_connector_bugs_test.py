"""Regression tests for known bugs in ``resurfemg.data_connector``.

Each test is named after the bug ID in ``bugs.md`` (A = adicht_reader,
C = config, L = converter_functions / file loading, P = peakset_class,
S = synthetic_data, Z = file_discovery, T = data_classes). The tests assert
the *intended* behaviour, so they fail while the bug is present and pass
once it is fixed. Where ``bugs.md`` lists more than one acceptable fix,
the test accepts each of them.
"""

import inspect
import json
import platform
import typing
import warnings
from types import SimpleNamespace

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import scipy.io as sio
import scipy.signal

from resurfemg.data_connector import adicht_reader
from resurfemg.data_connector import converter_functions as cf
from resurfemg.data_connector import synthetic_data as synth
from resurfemg.data_connector.adicht_reader import AdichtReader
from resurfemg.data_connector.config import Config, find_project_root
from resurfemg.data_connector.data_classes import (
    EmgDataGroup,
    TimeSeries,
    TimeSeriesGroup,
    VentilatorDataGroup,
)
from resurfemg.data_connector.file_discovery import find_files
from resurfemg.data_connector.peakset_class import PeaksSet

ON_WINDOWS = platform.system() == "Windows"


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


# ---------------------------------------------------------------------------
# Helpers for a fake ADInstruments file
# ---------------------------------------------------------------------------
class FakeChannel:
    """Minimal stand-in for an ``adi`` channel object."""

    def __init__(self, ch_id, name, fs, data, units="mV"):
        self.id = ch_id
        self.name = name
        self._data = [np.asarray(d, dtype=float) for d in data]
        self.n_records = len(self._data)
        self.n_samples = [len(d) for d in self._data]
        self.fs = list(fs)
        self.dt = [1 / f for f in self.fs]
        self.units = [units] * self.n_records

    def get_data(self, record_id, *_args, **_kwargs):
        # ADI record IDs are 1-based.
        return self._data[record_id - 1]


def _chan(ch_id, name, fs, n_samples=None, data=None, units="mV"):
    """Build a single-record channel."""
    if data is None:
        data = np.arange(n_samples, dtype=float)
    return FakeChannel(ch_id, name, [fs], [data], units=units)


def _make_reader(channels, n_records=1):
    """Build an AdichtReader around fake data, without touching the SDK."""
    reader = AdichtReader.__new__(AdichtReader)
    reader.file_path = "fake.adicht"
    reader.adicht_data = SimpleNamespace(
        channels=channels,
        records=[SimpleNamespace(id=i + 1) for i in range(n_records)],
    )
    reader._initialize_channel_map()
    reader._initialize_record_map()
    return reader


def _resample(reader, fs_target, channel_idx, record_idx=0):
    """Call resample_channel with an int index, falling back to a list.

    Used by tests that target another bug than A1, so that A1 does not
    mask them.
    """
    try:
        return reader.resample_channel(
            fs_target, channel_idx=channel_idx, record_idx=record_idx
        )
    except TypeError:
        return reader.resample_channel(
            fs_target, channel_idx=[channel_idx], record_idx=record_idx
        )


def _patch_adicht_reader(monkeypatch, reader):
    """Make ``load_adicht`` use ``reader`` instead of opening a file."""
    monkeypatch.setattr(
        adicht_reader, "AdichtReader", lambda *_args, **_kwargs: reader
    )


# ---------------------------------------------------------------------------
# Section A: adicht_reader.py
# ---------------------------------------------------------------------------
def test_a1_extract_data_resamples_channel():
    """A1: extract_data passes an int index to resample_channel."""
    reader = _make_reader(
        [_chan(1, "emg", 1000, 1000), _chan(2, "paw", 500, 500)]
    )
    df, fs = reader.extract_data(
        channel_idxs=[0, 1], record_idx=0, resample_channels={1: 1000}
    )
    assert list(df.columns) == ["emg", "paw"]
    assert fs == 1000


def test_a1_resample_channel_accepts_int_index():
    """A1: resample_channel(channel_idx=<int>) raises TypeError."""
    reader = _make_reader([_chan(1, "paw", 500, 500)])
    df = reader.resample_channel(1000, channel_idx=0, record_idx=0)
    assert list(df.columns) == ["paw"]


def test_a1_resample_channel_accepts_int_channel_id():
    """A1: the channel_id selector as a bare int raises TypeError."""
    reader = _make_reader([_chan(1, "paw", 500, 500)])
    df = reader.resample_channel(1000, record_idx=0, channel_id=1)
    assert list(df.columns) == ["paw"]


def test_a2_extract_data_all_channels_resampled():
    """A2: resampling every selected channel raises IndexError.

    Accepts either a clear ValueError or support for the case.
    Depends on A1.
    """
    reader = _make_reader([_chan(1, "emg", 500, 500)])
    try:
        _, fs = reader.extract_data(
            channel_idxs=[0], record_idx=0, resample_channels={0: 1000}
        )
    except ValueError:
        return
    assert fs == 1000


def test_a3_extract_data_resampled_length_matches():
    """A3: truncation makes the resampled channel one sample short.

    Both channels cover the same 10 s; 121 Hz -> 1000 Hz gives 9999
    instead of 10000 samples. Depends on A1.
    """
    reader = _make_reader(
        [_chan(1, "emg", 1000, 10000), _chan(2, "paw", 121, 1210)]
    )
    df, _ = reader.extract_data(
        channel_idxs=[0, 1], record_idx=0, resample_channels={1: 1000}
    )
    assert df.shape == (10000, 2)


def test_a4_extract_data_duplicate_channel_names():
    """A4: channels with the same name overwrite each other."""
    reader = _make_reader(
        [_chan(1, "EMG", 1000, 100), _chan(2, "EMG", 1000, 100)]
    )
    try:
        df, _ = reader.extract_data(channel_idxs=[0, 1], record_idx=0)
    except ValueError:
        return
    assert df.shape[1] == 2


def test_a5_get_channel_idx_both_selectors():
    """A5: passing both channel selectors silently returns []."""
    reader = _make_reader([_chan(1, "emg", 1000, 10)])
    with pytest.raises(ValueError):
        reader._get_channel_idx(channel_ids=[1], channel_idxs=[0])


def test_a5_get_record_idx_both_selectors():
    """A5: passing both record selectors silently returns 0."""
    reader = _make_reader([_chan(1, "emg", 1000, 10)])
    with pytest.raises(ValueError):
        reader._get_record_idx(record_id=1, record_idx=0)


def test_a6_get_record_idx_unknown_id():
    """A6: an unknown record_id returns None instead of raising."""
    reader = _make_reader([_chan(1, "emg", 1000, 10)])
    with pytest.raises(ValueError):
        reader._get_record_idx(record_id=99)


def test_a7_resample_channel_native_rate_warns():
    """A7: fs_target equal to the native rate raises UserWarning.

    It should emit a warning and return the original data.
    """
    reader = _make_reader([_chan(1, "emg", 1000, 1000)])
    with pytest.warns(UserWarning):  # noqa: PT030
        df = _resample(reader, 1000, 0)
    assert len(df) == 1000


def test_a8_resample_channel_anti_aliasing():
    """A8: downsampling without a low-pass filter aliases.

    A 330 Hz sine resampled to 200 Hz should be (almost) removed, not
    folded back to 70 Hz.
    """
    fs, fs_target = 1000, 200
    t = np.arange(2 * fs) / fs
    data = np.sin(2 * np.pi * 330 * t)
    reader = _make_reader([_chan(1, "emg", fs, data=data)])
    df = _resample(reader, fs_target, 0)
    y = df["emg"].to_numpy()
    y = y[len(y) // 10 : -len(y) // 10]
    rms = np.sqrt(np.nanmean(y**2))
    assert rms < 0.1


def test_a9_resample_channel_native_rate_float_compare():
    """A9: native rate not detected when 1 / dt != fs exactly.

    1 / (1 / 49) == 49.00000000000001.
    """
    reader = _make_reader([_chan(1, "emg", 49, 490)])
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        try:
            _resample(reader, 49, 0)
        except UserWarning:
            detected = True
        else:
            detected = any(issubclass(w.category, UserWarning) for w in rec)
    assert detected


def test_a9_extract_data_float_rate_compare():
    """A9: rates that differ only by float noise are treated as different."""
    reader = _make_reader(
        [_chan(1, "emg", 1000.0, 100), _chan(2, "paw", 1000.0 + 1e-10, 100)]
    )
    df, _ = reader.extract_data(channel_idxs=[0, 1], record_idx=0)
    assert df.shape == (100, 2)


def test_a10_resample_channel_hint_excludes_list():
    """A10: channel_idx is hinted as list but only one channel is used."""
    hint = (
        inspect.signature(AdichtReader.resample_channel)
        .parameters["channel_idx"]
        .annotation
    )
    assert all(
        typing.get_origin(arg) is not list for arg in typing.get_args(hint)
    )


def test_a11_metadata_table_units_joined():
    """A11: the units column prints as a list, e.g. "['mV']"."""
    reader = _make_reader([_chan(1, "emg", 1000, 10, units="mV")])
    reader.generate_metadata()
    row = reader.metadata_table.rows[0]
    assert row[-1] == "mV"


def test_a11_metadata_table_header_casing():
    """A11: header "timestep (s)" is not capitalised like the others."""
    reader = _make_reader([_chan(1, "emg", 1000, 10)])
    reader.generate_metadata()
    assert all(
        name[0].isupper() or name == "idx"
        for name in reader.metadata_table.field_names
    )


@pytest.mark.parametrize(
    ("method", "params"),
    [
        ("extract_data", ("channel_ids", "record_id")),
        ("resample_channel", ("channel_id", "record_id")),
    ],
)
def test_a12_id_selectors_are_explicit(method, params):
    """A12: ID selectors are hidden in **kwargs."""
    signature = inspect.signature(getattr(AdichtReader, method))
    for param in params:
        assert param in signature.parameters


# ---------------------------------------------------------------------------
# Section C: config.py
# ---------------------------------------------------------------------------
@pytest.fixture
def config_file(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"root_data": str(root)}), encoding="utf-8")
    return path


def test_c1_load_accepts_directory(config_file):
    """C1: a directory as location crashes instead of using config.json."""
    cfg = Config(location=config_file.parent)
    assert cfg.get_directory("root_data") == config_file.parent / "data"


def test_c2_find_project_root_uses_current_cwd(tmp_path, monkeypatch):
    """C2: the default start dir is the cwd at import time."""
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert find_project_root() == tmp_path.resolve()


def test_c3_load_verbose_is_visible(config_file, capsys):
    """C3: verbose=True logs at INFO level, hidden by default."""
    cfg = Config(location=config_file)
    capsys.readouterr()
    cfg.load(config_file, verbose=True)
    assert str(config_file) in capsys.readouterr().out


def test_c4_setup_config_custom_json_name(config_file, tmp_path):
    """C4: a *.json path not named config.json is treated as a folder."""
    cfg = Config(location=config_file)
    target = tmp_path / "custom.json"
    result = cfg.setup_config(location=target, force=True)
    assert result == target.resolve()
    assert target.is_file()


def test_c5_get_default_layout_has_no_side_effect(config_file):
    """C5: get_default_layout silently sets self.default_locations."""
    cfg = Config(location=config_file)
    cfg.default_locations = ("sentinel",)
    cfg.get_default_layout()
    assert cfg.default_locations == ("sentinel",)


# ---------------------------------------------------------------------------
# Section L: converter_functions.py, file loading
# ---------------------------------------------------------------------------
@pytest.fixture
def csv_file(tmp_path):
    """Column-oriented CSV, 3 channels x 200 samples, no header."""
    data = np.column_stack([np.arange(200) + 1000 * j for j in range(3)])
    path = tmp_path / "data.csv"
    np.savetxt(path, data, delimiter=",")
    return path, data


def test_l1_select_channels_accepts_numpy_indices(csv_file):
    """L1: np.int64 indices are rejected as "not an int"."""
    path, data = csv_file
    np_data, data_df, _ = cf.load_file(
        path, verbose=False, channel_idxs=np.array([0, 2])
    )
    assert np_data.shape == (2, data.shape[0])
    assert data_df.shape == (data.shape[0], 2)


def test_l2_select_channels_is_applied(csv_file):
    """L2: the channel selection only changed the metadata."""
    path, data = csv_file
    np_data, data_df, metadata = cf.load_file(
        path, verbose=False, channel_idxs=[1]
    )
    assert data_df.shape == (data.shape[0], 1)
    np.testing.assert_array_equal(np_data[0], data[:, 1])
    assert metadata["channel_idxs"] == [1]


def test_l3_load_biopac_txt(tmp_path):
    """L3: .txt files fail because of the verbose argument."""
    lines = [
        "Paw_EMG.gtl",
        "0.5 msec/sample",
        "2 channels",
        "Paw - TSD104A - Blood Pressure, DA100C",
        "cmH2O",
        "EMGdi - EMG100C",
        "mV",
        "CH1\tCH2",
        "5\t5",
        *[f"{i}.0\t{-i}.0" for i in range(5)],
    ]
    path = tmp_path / "biopac.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    np_data, _, metadata = cf.load_file(path, verbose=False)
    assert np_data.shape == (2, 5)
    assert metadata["fs"] == 2000


@pytest.mark.skipif(not ON_WINDOWS, reason="load_adicht is Windows-only")
def test_l4_load_adicht_mixed_rates_subset(monkeypatch):
    """L4: the fallback returns positions in fs_sel, not channel indices."""
    reader = _make_reader(
        [
            _chan(1, "ch0", 100, 10),
            _chan(2, "ch1", 1000, 100),
            _chan(3, "ch2", 1000, 100),
        ]
    )
    _patch_adicht_reader(monkeypatch, reader)
    with pytest.warns(UserWarning):  # noqa: PT030
        _, metadata = cf.load_adicht(
            "fake.adicht", record_idx=0, channel_idxs=[0, 2], verbose=False
        )
    assert metadata["channel_idxs"] == [2]
    assert metadata["labels"] == ["ch2"]


@pytest.mark.skipif(not ON_WINDOWS, reason="load_adicht is Windows-only")
def test_l5_load_adicht_rate_check_uses_record_idx(monkeypatch):
    """L5: the rate check reads record 0 instead of record_idx."""
    ch0 = FakeChannel(1, "ch0", [1000, 1000], [np.zeros(50), np.zeros(100)])
    ch1 = FakeChannel(2, "ch1", [500, 1000], [np.zeros(25), np.ones(100)])
    reader = _make_reader([ch0, ch1], n_records=2)
    _patch_adicht_reader(monkeypatch, reader)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        data_df, metadata = cf.load_adicht(
            "fake.adicht", record_idx=1, verbose=False
        )
    assert metadata["channel_idxs"] == [0, 1]
    assert data_df.shape == (100, 2)


@pytest.mark.skipif(not ON_WINDOWS, reason="load_adicht is Windows-only")
def test_l6_load_adicht_metadata_key(monkeypatch):
    """L6: the metadata key "record_id" holds the record index."""
    reader = _make_reader([_chan(1, "ch0", 1000, 10)])
    _patch_adicht_reader(monkeypatch, reader)
    _, metadata = cf.load_adicht("fake.adicht", record_idx=0, verbose=False)
    assert "record_idx" in metadata


def test_l6_load_adicht_typo():
    """L6: typo "availabe" in the non-Windows error message."""
    assert "availabe" not in inspect.getsource(cf.load_adicht)


def test_l7_validate_channel_labels_wrong_length():
    """L7: labels with the wrong length are ignored without notice."""
    data_df = pd.DataFrame(np.zeros((10, 2)))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        try:
            cf._validate_channel_labels(data_df, ["only_one"], verbose=False)
        except (ValueError, UserWarning):
            return
    assert len(rec) > 0


def test_l8_row_wise_check_renamed(csv_file):
    """L8: _chech_row_wise is misspelled and returns the inverse."""
    path, _ = csv_file
    assert hasattr(cf, "_is_column_oriented")
    assert cf._is_column_oriented(path) is True


def test_l9_load_mat_quiet(tmp_path, capsys):
    """L9: load_mat prints even with verbose=False."""
    path = tmp_path / "data.mat"
    sio.savemat(path, {"data": np.zeros((2, 50))})
    capsys.readouterr()
    cf.load_mat(path, "data", verbose=False)
    assert capsys.readouterr().out == ""


def test_l9_load_csv_quiet(csv_file, capsys):
    """L9: load_csv prints even with verbose=False."""
    path, _ = csv_file
    capsys.readouterr()
    cf.load_csv(path, force_col_reading=False, verbose=False)
    assert capsys.readouterr().out == ""


def test_l9_load_npy_quiet(tmp_path, capsys):
    """L9: load_npy prints even with verbose=False."""
    path = tmp_path / "data.npy"
    np.save(path, np.zeros((2, 50)))
    capsys.readouterr()
    cf.load_npy(path, verbose=False)
    assert capsys.readouterr().out == ""


def test_l10_dvrmn_csv_freq_find_ten_hours(tmp_path):
    """L10: hours are parsed from one character."""
    n_samples = 36000
    times = ["0:00:00.000"] * (n_samples - 1) + ["10:00:00.000"]
    path = tmp_path / "dvrmn.csv"
    pd.DataFrame({"Time": times}).to_csv(path, index=False)
    assert cf.dvrmn_csv_freq_find(path) == 1


@pytest.mark.parametrize("orientation", ["tall", "wide"])
def test_l11_load_npy_orientation(tmp_path, orientation):
    """L11: .npy data ends up with channels as DataFrame rows."""
    n_samples, n_channels = 1000, 3
    data = np.column_stack(
        [np.arange(n_samples) + 10000 * j for j in range(n_channels)]
    ).astype(float)
    to_save = data if orientation == "tall" else data.T
    path = tmp_path / "data.npy"
    np.save(path, to_save)
    np_data, data_df, _ = cf.load_file(path, verbose=False)
    assert data_df.shape == (n_samples, n_channels)
    assert np_data.shape == (n_channels, n_samples)


def test_l12_load_mat_keeps_channel_order(tmp_path):
    """L12: np.rot90 reverses the channel order of tall arrays."""
    n_samples, n_channels = 1000, 3
    data = np.column_stack(
        [np.arange(n_samples) + 10000 * j for j in range(n_channels)]
    ).astype(float)
    path = tmp_path / "data.mat"
    sio.savemat(path, {"data": data})
    data_df, _ = cf.load_mat(path, "data", verbose=False)
    np.testing.assert_array_equal(data_df.to_numpy(), data)


def test_l12_load_npy_keeps_channel_order(tmp_path):
    """L12: np.rot90 reverses the channel order of tall .npy arrays.

    Checks the order only, independent of the orientation bug L11.
    """
    n_samples, n_channels = 1000, 3
    data = np.column_stack(
        [np.arange(n_samples) + 10000 * j for j in range(n_channels)]
    ).astype(float)
    path = tmp_path / "data.npy"
    np.save(path, data)
    _, data_df, _ = cf.load_file(path, verbose=False)
    loaded = data_df.to_numpy()
    channel_axis = 0 if loaded.shape[0] == n_channels else 1
    channel_means = loaded.mean(axis=1 - channel_axis)
    assert np.all(np.diff(channel_means) > 0)


@pytest.mark.skipif(not ON_WINDOWS, reason="load_adicht is Windows-only")
def test_l13_load_adicht_resample_before_rate_check(monkeypatch):
    """L13: channels are dropped although resampling would equalize them.

    Depends on A1.
    """
    reader = _make_reader(
        [_chan(1, "emg", 1000, 1000), _chan(2, "paw", 500, 500)]
    )
    _patch_adicht_reader(monkeypatch, reader)
    data_df, metadata = cf.load_adicht(
        "fake.adicht",
        record_idx=0,
        resample_channels={1: 1000},
        verbose=False,
    )
    assert metadata["channel_idxs"] == [0, 1]
    assert data_df.shape == (1000, 2)


def test_l14_poly_dvrman_trims_padding(monkeypatch):
    """L14: the Poly5 zero padding is returned."""
    fake = SimpleNamespace(samples=np.ones((18, 120)), num_samples=100)
    monkeypatch.setattr(cf, "Poly5Reader", lambda *_a, **_k: fake)
    assert cf.poly_dvrman("fake.Poly5").shape == (12, 100)


# ---------------------------------------------------------------------------
# Section P: peakset_class.py
# ---------------------------------------------------------------------------
@pytest.fixture
def peak_set():
    signal = np.zeros(100)
    t_data = np.arange(100) / 10
    return PeaksSet(signal, t_data, peak_idxs=np.array([10, 40, 70]))


def test_p1_evaluate_validity_uses_all_tests(peak_set):
    """P1: a later passing test overwrites an earlier failure."""
    peak_idx = peak_set.peak_df["peak_idx"]
    peak_set.evaluate_validity(
        pd.DataFrame({"peak_idx": peak_idx, "test_a": [False, True, True]})
    )
    peak_set.evaluate_validity(
        pd.DataFrame({"peak_idx": peak_idx, "test_b": [True, True, True]})
    )
    assert peak_set.peak_df["valid"].tolist() == [False, True, True]


def test_p2_slope_window_is_named_in_samples():
    """P2: slope_window_s is in samples, not seconds."""
    params = inspect.signature(PeaksSet.detect_on_offset).parameters
    assert "slope_window" in params


def test_p3_peak_idxs_accepts_series():
    """P3: a pd.Series of peak indices raises TypeError."""
    ps = PeaksSet(np.zeros(100), np.arange(100), pd.Series([10, 20, 30]))
    assert ps.peak_df["peak_idx"].tolist() == [10, 20, 30]


def test_p3_peak_idxs_rejects_2d():
    """P3: nested lists are not checked for being 1-D."""
    with pytest.raises((ValueError, TypeError)):
        PeaksSet(np.zeros(100), np.arange(100), [[10, 20], [30, 40]])


def test_p4_evaluate_validity_without_peak_idx(peak_set):
    """P4: evaluate_validity raises a bare ValueError without peak_idx.

    Accepts either support for a missing peak_idx column or a clear
    error that mentions it.
    """
    try:
        peak_set.evaluate_validity(pd.DataFrame({"test": [True, False, True]}))
    except ValueError as e:
        assert "peak_idx" in str(e)  # noqa: PT017
        return
    assert peak_set.peak_df["valid"].tolist() == [True, False, True]


def test_p5_error_message_names_type():
    """P5: error messages contain unformatted placeholders."""
    with pytest.raises(TypeError, match="str"):
        PeaksSet("not an array", np.arange(10))


def test_p6_detect_on_offset_unknown_method(peak_set):
    """P6: an unknown method raises KeyError instead of ValueError."""
    with pytest.raises(ValueError):
        peak_set.detect_on_offset(method="bogus")


def test_p7_update_test_outcomes_extra_rows(peak_set):
    """P7: extra rows in tests_df_new are dropped silently."""
    new = pd.DataFrame(
        {"peak_idx": [10, 40, 70, 90], "value": [1.0, 2.0, 3.0, 4.0]}
    )
    with pytest.raises(ValueError):
        peak_set.update_test_outcomes(new)


def test_p8_update_test_values_name():
    """P8: update_test_outcomes updates values, not outcomes."""
    assert hasattr(PeaksSet, "update_test_values")


# ---------------------------------------------------------------------------
# Section S: synthetic_data.py
# ---------------------------------------------------------------------------
def _p_mus(t_end=30, fs=100):
    pattern = synth.respiratory_pattern_generator(t_end=t_end, fs=fs, rr=20)
    return 10 * synth.simulate_muscle_dynamics(pattern, fs=fs)


def test_s1_simulate_ventilator_default_occlusions():
    """S1: the default t_occ_bool=None crashes."""
    p_mus = _p_mus()
    y_vent = synth.simulate_ventilator_data(p_mus)
    assert y_vent.shape == (3, len(p_mus))


def test_s2_simulate_ventilator_adds_noise():
    """S2: the pressure noise is multiplied by 0."""
    p_mus = _p_mus()
    try:
        y_1 = synth.simulate_ventilator_data(p_mus, noise_amp=1)
        y_2 = synth.simulate_ventilator_data(p_mus, noise_amp=1)
    except (UserWarning, TypeError):
        y_1 = synth.simulate_ventilator_data(p_mus)
        y_2 = synth.simulate_ventilator_data(p_mus)
    assert not np.allclose(y_1[0], y_2[0])


def test_s3_occlusion_in_last_cycle():
    """S3: an occlusion in the last cycle crashes on a slice mismatch.

    Accepts a clear up-front ValueError or a clipped cycle.
    """
    try:
        pattern = synth.respiratory_pattern_generator(
            t_end=12, fs=100, rr=12, t_p_occs=[11]
        )
    except ValueError as e:
        assert "broadcast" not in str(e)  # noqa: PT017
        return
    assert len(pattern) == 1200


def test_s4_simulate_emg_amplitude():
    """S4: the EMG RMS at full activation is 2 * emg_amp."""
    emg = synth.simulate_emg(
        np.ones(200_000), fs_emg=2048, emg_amp=5, drift_amp=0, noise_amp=0
    )
    assert np.sqrt(np.mean(emg**2)) == pytest.approx(5, rel=0.1)


def test_s4_simulate_emg_noise_amplitude():
    """S4: the noise RMS is 2 * noise_amp."""
    emg = synth.simulate_emg(
        np.zeros(200_000), fs_emg=2048, emg_amp=0, drift_amp=0, noise_amp=2
    )
    assert np.sqrt(np.mean(emg**2)) == pytest.approx(2, rel=0.1)


def test_s4_simulate_emg_drift_amplitude():
    """S4: the drift RMS is far below drift_amp at 2048 Hz."""
    emg = synth.simulate_emg(
        np.zeros(2048 * 600),
        fs_emg=2048,
        emg_amp=0,
        drift_amp=100,
        noise_amp=0,
    )
    assert 50 < np.sqrt(np.mean(emg**2)) < 200


def test_s5_occlusion_in_first_half_second():
    """S5: an occlusion in the first 0.5 s gives NaN pressure."""
    p_mus = _p_mus(t_end=10)
    t_occ_bool = np.zeros(len(p_mus), dtype=bool)
    t_occ_bool[10:30] = True
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        y_vent = synth.simulate_ventilator_data(p_mus, t_occ_bool=t_occ_bool)
    assert not np.any(np.isnan(y_vent))


def test_s6_volume_held_during_occlusion():
    """S6: volume restarts from 0 after each occlusion.

    Assumes the intended behaviour is to hold the pre-occlusion volume;
    check the intent before fixing.
    """
    p_mus = _p_mus()
    t_occ_bool = np.zeros(len(p_mus), dtype=bool)
    t_occ_bool[1000:1100] = True
    y_vent = synth.simulate_ventilator_data(p_mus, t_occ_bool=t_occ_bool)
    np.testing.assert_allclose(y_vent[2, 1000:1100], y_vent[2, 999])


@pytest.mark.parametrize(
    ("func", "arg"),
    [
        (synth.simulate_emg, np.ones(1000)),
        (synth.simulate_ventilator_data, np.ones(200)),
    ],
)
def test_s7_simulations_are_reproducible(func, arg):
    """S7: the global RNG has no seed parameter."""
    assert "rng" in inspect.signature(func).parameters
    np.testing.assert_array_equal(func(arg, rng=0), func(arg, rng=0))


def test_s8_late_occlusion_warning(capsys):
    """S8: the late-occlusion warning uses print.

    Moot if S3 is fixed by raising a ValueError.
    """
    try:
        with pytest.warns(UserWarning):  # noqa: PT030
            synth.respiratory_pattern_generator(
                t_end=12, fs=100, rr=12, t_p_occs=[11]
            )
    except ValueError:
        return
    assert capsys.readouterr().out == ""


# ---------------------------------------------------------------------------
# Section Z: file_discovery.py
# ---------------------------------------------------------------------------
@pytest.fixture
def file_tree(tmp_path):
    for patient, date, name in [
        ("p01", "d1", "rec1.poly5"),
        ("p01", "d2", "rec2.poly5"),
        ("p02", "d1", "rec1.poly5"),
    ]:
        folder = tmp_path / patient / date
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text("", encoding="utf-8")
    (tmp_path / "README").write_text("", encoding="utf-8")
    return tmp_path


def test_z1_find_files_keeps_folder_levels(file_tree):
    """Z1: find_files appends "files" to the caller's list."""
    levels = ["patient", "date"]
    find_files(file_tree, extension_regex="poly5", folder_levels=levels)
    assert levels == ["patient", "date"]
    files = find_files(
        file_tree, extension_regex="poly5", folder_levels=levels
    )
    assert len(files) == 3


def test_z2_find_files_trailing_separator(file_tree):
    """Z2: a trailing separator makes every file look one level deeper."""
    files = find_files(
        str(file_tree) + "/",
        extension_regex="poly5",
        folder_levels=["patient", "date"],
        verbose=False,
    )
    assert len(files) == 3


def test_z3_find_files_pattern_names():
    """Z3: *_regex parameters take glob patterns."""
    params = inspect.signature(find_files).parameters
    assert "file_name_pattern" in params
    assert "extension_pattern" in params


def test_z4_folder_levels_str_and_type_errors(file_tree):
    """Z4: str folder_levels and TypeError for wrong types."""
    files = find_files(
        file_tree,
        extension_regex="poly5",
        folder_levels="patient",
        verbose=False,
    )
    assert list(files.columns) == ["patient", "files"]
    with pytest.raises(TypeError):
        find_files(file_tree, folder_levels=3)


def test_z5_find_files_without_extension(file_tree):
    """Z5: files without an extension can never match."""
    files = find_files(file_tree, extension_regex=None, verbose=False)
    assert "README" in files["files"].tolist()


# ---------------------------------------------------------------------------
# Section T: data_classes.py
# ---------------------------------------------------------------------------
def _emg_with_ecg(fs=1000, duration_s=20, seed=0):
    """Noise with an ECG-like spike every second."""
    rng = np.random.default_rng(seed)
    n_samples = fs * duration_s
    emg = rng.normal(0, 1, n_samples)
    peaks = np.arange(fs // 2, n_samples - fs // 2, fs)
    t_pulse = np.arange(-fs // 20, fs // 20) / fs
    pulse = 30 * np.exp(-(t_pulse**2) / (2 * 0.005**2))
    for peak in peaks:
        emg[peak - fs // 20 : peak + fs // 20] += pulse
    return emg, peaks


def _pressure_with_occlusions(fs=100, duration_s=30, occ_s=(10, 20)):
    """PEEP of 5 with 1 s dips to -10 cmH2O; returns (p, dip indices)."""
    t = np.arange(fs * duration_s) / fs
    p = np.full(t.shape, 5.0)
    for t_occ in occ_s:
        mask = np.abs(t - t_occ) < 0.5
        p[mask] -= 15 * np.cos(np.pi * (t[mask] - t_occ))
    return p, np.array(occ_s) * fs


def _env_timeseries(fs=100, duration_s=20):
    """Envelope with a breath every 4 s, baseline and peak set "breaths"."""
    t = np.arange(fs * duration_s) / fs
    peaks = np.arange(2, duration_s, 4) * fs
    env = np.ones(t.shape)
    for peak in peaks:
        env += 5 * np.exp(-((t - peak / fs) ** 2) / (2 * 0.3**2))
    ts = TimeSeries(env, fs=fs)
    ts["env"] = env
    ts["baseline"] = np.full(t.shape, 1.2)
    ts.set_peaks(peak_idxs=peaks, signal=env, peak_set_name="breaths")
    ps = ts.peaks["breaths"]
    ps.peak_df["start_idx"] = peaks - fs
    ps.peak_df["end_idx"] = peaks + fs
    ps.peak_df["valid"] = True
    return ts, peaks


def test_t1_base_group_has_methods():
    """T1: TimeSeriesGroup gets its wrappers only in subclasses."""
    group = TimeSeriesGroup(
        np.random.default_rng(0).normal(size=(2, 500)), fs=100
    )
    group.envelope(env_window=10, signal_io=("raw", "env"))
    assert all("env" in channel._y_data for channel in group)


def test_t2_timeseries_fs_from_t_data():
    """T2: t_data without fs raises TypeError."""
    ts = TimeSeries(np.zeros(500), t_data=np.arange(500) / 100)
    assert ts.param["fs"] == 100


def test_t2_group_fs_from_t_data():
    """T2: the same in TimeSeriesGroup._resolve_time."""
    group = EmgDataGroup(np.zeros((2, 500)), t_data=np.arange(500) / 100)
    assert group.fs == 100


def test_t3_find_occluded_breaths_without_start_idx():
    """T3: the default call raises KeyError on kwargs["start_idx"]."""
    p, dips = _pressure_with_occlusions()
    group = VentilatorDataGroup(p[None, :], fs=100, labels=["Paw"])
    group.find_occluded_breaths(peep=5)
    np.testing.assert_allclose(
        group[0].peaks["Pocc"]["peak_idx"], dips, atol=2
    )


def test_t3_find_occluded_breaths_absolute_indices():
    """T3 / D1: with start_idx, peaks must be absolute and offset once."""
    p, dips = _pressure_with_occlusions()
    group = VentilatorDataGroup(p[None, :], fs=100, labels=["Paw"])
    group.find_occluded_breaths(peep=5, start_idx=500)
    np.testing.assert_allclose(
        group[0].peaks["Pocc"]["peak_idx"], dips, atol=2
    )


def test_t4_wavelet_denoising_uses_peakset_name():
    """T4: wavelet_denoising reads self.peaks["ecg"]."""
    emg, peaks = _emg_with_ecg()
    ts = TimeSeries(emg, fs=1000)
    ts.set_peaks(peak_idxs=peaks, signal=emg, peak_set_name="my_ecg")
    ts.wavelet_denoising(signal_io=("raw", "clean"), ecg_peakset_name="my_ecg")
    assert "clean" in ts._y_data


def test_t5_plot_peaks_valid_only():
    """T5: valid_only=True crashes on int(<array>)."""
    ts, _ = _env_timeseries()
    ts.peaks["breaths"].peak_df["valid"] = [True, False, True, True, True]
    ts.plot_peaks("breaths", valid_only=True)
    assert len(plt.gcf().axes) == 4


def _add_bell_params(ts):
    ps = ts.peaks["breaths"]
    ps.peak_df["bell_y_min"] = 1.0
    ps.peak_df["bell_a"] = 5.0
    ps.peak_df["bell_b"] = ps.peak_df["peak_idx"] / ts.param["fs"]
    ps.peak_df["bell_c"] = 0.4


def test_t6_plot_curve_fits_single_axis():
    """T6: one Axes with several peaks raises in the first loop."""
    ts, peaks = _env_timeseries()
    _add_bell_params(ts)
    _, ax = plt.subplots()
    ts.plot_curve_fits("breaths", axes=ax)
    assert len(ax.lines) == len(peaks)


def test_t6_plot_curve_fits_draws_once_per_axis():
    """T6: with one Axes per peak, every curve is drawn twice."""
    ts, peaks = _env_timeseries()
    _add_bell_params(ts)
    _, axes = plt.subplots(1, len(peaks))
    ts.plot_curve_fits("breaths", axes=axes)
    assert [len(ax.lines) for ax in axes] == [1] * len(peaks)


def test_t7_plot_curve_fits_axes_none():
    """T7: axes=None fails on None.plot."""
    ts, _ = _env_timeseries()
    _add_bell_params(ts)
    ts.plot_curve_fits("breaths", axes=None)


def test_t7_plot_aub_axes_none():
    """T7: axes=None fails on None.plot."""
    ts, _ = _env_timeseries()
    ts.peaks["breaths"].peak_df["aub_y_ref"] = 0.5
    ts.plot_aub("breaths", axes=None, signal_io=("env",))


def test_t7_plot_markers_one_axis_one_peak():
    """T7: one Axes and exactly one peak plots nothing."""
    ts, _ = _env_timeseries()
    _, ax = plt.subplots()
    ts.plot_markers("breaths", axes=ax, idx_to_plot=[0])
    assert len(ax.lines) >= 1


@pytest.mark.parametrize("method", ["gating", "wavelet_denoising"])
def test_t8_deprecated_signal_type_writes_clean(method):
    """T8: the deprecated signal_type overwrites "filt"."""
    emg, peaks = _emg_with_ecg()
    ts = TimeSeries(emg, fs=1000)
    ts.set_peaks(peak_idxs=peaks, signal=emg, peak_set_name="ecg")
    with pytest.warns(FutureWarning):
        getattr(ts, method)(signal_type="raw")
    assert "clean" in ts._y_data
    assert "filt" not in ts._y_data


def test_t9_find_occluded_breaths_pressure_idx_zero():
    """T9: pressure_idx=0 is treated as missing."""
    p, _ = _pressure_with_occlusions()
    group = VentilatorDataGroup(
        np.vstack([p, p]), fs=100, labels=["Pcustom", "Paw"]
    )
    group.find_occluded_breaths(pressure_idx=0, peep=5, start_idx=0)
    assert "Pocc" in group[0].peaks
    assert "Pocc" not in group[1].peaks


def _volume_pressure(fs=100, duration_s=30):
    t = np.arange(fs * duration_s) / fs
    volume = 0.5 * (1 - np.cos(2 * np.pi * t / 3))
    pressure = 5 + 5 * (1 - np.cos(2 * np.pi * (t - 1) / 3))
    return volume, pressure


def test_t9_find_ventilator_peaks_volume_idx_zero():
    """T9: v_vent_idx = 0 falls through to the pressure channel."""
    volume, pressure = _volume_pressure()
    group = VentilatorDataGroup(
        np.vstack([volume, pressure]), fs=100, labels=["V", "Paw"]
    )
    group.find_ventilator_peaks()
    expected, _ = scipy.signal.find_peaks(volume)
    np.testing.assert_allclose(
        group[0].peaks["ventilator_breaths"]["peak_idx"], expected, atol=2
    )


def test_t10_group_gating_with_ecg_peak_idxs():
    """T10: the set_peaks branch passes ecg_peak_idxs to set_peaks."""
    emg, peaks = _emg_with_ecg()
    group = EmgDataGroup(
        np.vstack([emg, emg, emg]), fs=1000, labels=["a", "b", "c"]
    )
    with pytest.warns(FutureWarning):
        group.gating(
            channel_idxs=[1], ecg_peak_idxs=peaks, signal_io=("raw", "clean")
        )
    assert "clean" in group[1]._y_data


def test_t10_group_gating_detects_ecg_on_selected_channels():
    """T10: ECG detection runs on all channels, not channel_idxs."""
    emg, _ = _emg_with_ecg()
    group = EmgDataGroup(
        np.vstack([emg, emg, emg]), fs=1000, labels=["a", "b", "c"]
    )
    with pytest.warns(FutureWarning):
        group.gating(channel_idxs=[1], signal_io=("raw", "clean"))
    assert "ecg" in group[1].peaks
    assert "ecg" not in group[0].peaks
    assert "ecg" not in group[2].peaks


def test_t11_find_ventilator_peaks_start_idx():
    """T11 / D2: peaks with start_idx must be absolute and offset once."""
    volume, pressure = _volume_pressure()
    group = VentilatorDataGroup(
        np.vstack([volume, pressure]), fs=100, labels=["Vvent", "Paw"]
    )
    group.find_ventilator_peaks(channel_io=(0, [0]), start_idx=200)
    expected, _ = scipy.signal.find_peaks(volume)
    np.testing.assert_allclose(
        group[0].peaks["ventilator_breaths"]["peak_idx"],
        expected[expected > 200],
        atol=2,
    )


@pytest.mark.parametrize("method", ["gating", "wavelet_denoising"])
def test_t12_deprecated_ecg_peak_idxs_new_peakset(method):
    """T12: inverted check raises "already detected" for a new peak set."""
    emg, peaks = _emg_with_ecg()
    ts = TimeSeries(emg, fs=1000)
    with pytest.warns(FutureWarning):
        getattr(ts, method)(signal_io=("raw", "clean"), ecg_peak_idxs=peaks)
    assert "clean" in ts._y_data


def test_t13_timeseries_rejects_2d():
    """T13: a 2-D y_raw is stored as multichannel "raw"."""
    with pytest.raises(ValueError):
        TimeSeries(np.zeros((2, 100)), fs=10)


def test_t14_fallback_warning_names_signal_used():
    """T14: the fallback warning always says "using raw data"."""
    ts = TimeSeries(np.zeros(100), fs=10)
    ts["filt"] = np.ones(100)
    with pytest.warns(UserWarning) as rec:  # noqa: PT030
        ts.signal_type_data("clean")
    message = str(rec[0].message)
    assert "filt" in message
    assert "raw data" not in message


def test_t15_link_peak_set_no_duplicates():
    """T15: duplicate matches create duplicate rows."""
    ts, _ = _env_timeseries()
    t_reference = np.array([2.0, 2.05])
    ts.link_peak_set("breaths", t_reference_peaks=t_reference)
    linked = ts.peaks["breaths_linked"]["peak_idx"]
    assert len(linked) == len(np.unique(linked))


def test_t16_detect_emg_breaths_end_idx_zero():
    """T16: end_idx=0 is treated as None (whole signal)."""
    ts, _ = _env_timeseries()
    try:
        ts.detect_emg_breaths(start_idx=0, end_idx=0, peak_set_name="b0")
    except ValueError:
        return
    assert len(ts.peaks["b0"]) == 0


def test_t17_run_deprecation_message():
    """T17: the run() deprecation message has stray quotes/commas."""
    group = EmgDataGroup(np.zeros((2, 500)), fs=100)
    with pytest.warns(FutureWarning) as rec:
        group.run("envelope", env_window=10, signal_io=("raw", "env"))
    message = str(rec[0].message)
    assert '",' not in message
    assert "'," not in message


def test_t18_set_ecg_idx_case_insensitive():
    """T18: set_ecg_idx matches labels case-sensitively."""
    group = EmgDataGroup(np.zeros((2, 500)), fs=100, labels=["EMG", "ECG"])
    group.set_ecg_idx("ecg")
    assert group.ecg_idx == 1


def test_t19_get_ecg_peaks_filters_once(monkeypatch):
    """T19: the raw signal is band-pass filtered twice."""
    from resurfemg.preprocessing import filtering  # noqa: PLC0415

    calls = []
    original = filtering.emg_bandpass_butter

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(filtering, "emg_bandpass_butter", counting)
    emg, _ = _emg_with_ecg()
    ts = TimeSeries(emg, fs=1000)
    ts.get_ecg_peaks()
    assert len(calls) == 1


def test_t20_numpy_channel_indices():
    """T20: np.int64 channel keys are rejected."""
    group = EmgDataGroup(np.zeros((2, 500)), fs=100)
    assert group[np.int64(1)] is group.channels[1]
    group.envelope(
        channel_idxs=np.array([0, 1]), env_window=10, signal_io=("raw", "env")
    )
    assert all("env" in channel._y_data for channel in group)
