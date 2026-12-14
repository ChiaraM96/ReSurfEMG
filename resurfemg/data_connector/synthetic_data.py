"""Generate synthetic respiratory EMG and ventilator signals.

Copyright 2022 Netherlands eScience Center and University of Twente.
Licensed under the Apache License, version 2.0. See LICENSE for details.

Building blocks for simulated data: an on/off breathing pattern, muscle
activation dynamics, surface EMG with drift and noise, and ventilator
pressure, flow and volume under pressure support with occlusion
manoeuvres.
"""

import warnings

import numpy as np
import pandas as pd
from numpy.random import Generator
from numpy.typing import ArrayLike, NDArray
from scipy import signal

from resurfemg.preprocessing import filtering as filt

DEFAULT_LUNG_MECHANICS = {
    "c": 0.050,
    "r": 5,
}
DEFAULT_VENT_SETTINGS = {
    "dp": 5,
    "peep": 5,
    "flow_cycle": 0.25,  # Fraction F_max
    "flow_trigger": 2,  # L/min
    "tau_dp_up": 10,
    "tau_dp_down": 5,
}

DEFAULT_VENT_STATUS = {
    "p_set": 0,
    "active": False,
    "sensitive": True,
    "F_max": 0,
}

F_HIGH = 0.05  # Hz


def respiratory_pattern_generator(
    t_end: float = 7 * 60,
    fs: int = 2048,
    rr: float = 22,
    ie_ratio: float = 1 / 2,
    t_p_occs: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Simulate an on/off respiratory muscle activation pattern.

    Returns a square wave that is 1 during inspiration and 0 during
    expiration, for use as input to :func:`simulate_muscle_dynamics`.
    Each occlusion time is rounded down to the start of a respiratory
    cycle, and one full cycle is inserted there, starting with
    inspiration.

    Parameters
    ----------
    t_end : float, optional
        Duration in seconds. Default is 420 (7 min).
    fs : int, optional
        Sampling rate in Hz. Default is 2048.
    rr : float, optional
        Respiratory rate in breaths per minute. Default is 22.
    ie_ratio : float, optional
        Ratio of inspiratory to expiratory time. Default is 1/2, i.e.
        inspiration takes one third of each cycle.
    t_p_occs : ArrayLike | None, optional
        Time, or sequence of times, of occlusion manoeuvres in seconds.
        Each must be at least one respiratory cycle before ``t_end``.
        Default is None, no occlusions.

    Returns
    -------
    NDArray[np.float64]
        Pattern of 0s and 1s with ``int(t_end * fs)`` samples.

    Raises
    ------
    ValueError
        If any occlusion time is beyond ``t_end``.
    UserWarning
        If any occlusion starts less than one respiratory cycle before
        ``t_end``.
    """
    ie_fraction = ie_ratio / (ie_ratio + 1)
    if t_p_occs is None:
        t_occs = np.array([])
    else:
        t_occs = np.floor(np.array(t_p_occs) * rr / 60) * 60 / rr

    cycle_s = 60 / rr

    for t_req, t_occ in zip(
        np.atleast_1d(t_p_occs or []), t_occs, strict=True
    ):
        if t_occ >= t_end:
            msg = f"Occlusion at t={t_req} s is beyond t_end={t_end} s."
            raise ValueError(msg)
        if t_occ + cycle_s > t_end:
            warnings.warn(
                f"Occlusion at t={t_req} s starts less than one respiratory "
                f"cycle ({cycle_s:.2f} s) before t_end; it will be truncated.",
                stacklevel=2,
            )
    # time axis
    t_emg = np.array([i / fs for i in range(int(t_end * fs))])
    pattern_length = fs * 60 / rr  # samples per breath
    n_breath = int(pattern_length) + 1
    # reference signal pattern generator
    respiratory_pattern = (
        np.asarray(
            signal.square(t_emg * rr / 60 * 2 * np.pi + 0.5, ie_fraction) + 1
        )
        / 2
    )
    blocker = np.arange(n_breath) / pattern_length * 2 * np.pi
    squared_wave = (signal.square(blocker, ie_fraction) + 1) / 2
    for t_occ in t_occs:
        i_occ = int(t_occ * fs)
        # if the occlusion is too close to the end of the signal,
        # we will only fill the remaining part of the signal
        seg = respiratory_pattern[i_occ : i_occ + n_breath]
        seg[:] = squared_wave[: len(seg)]
    return respiratory_pattern


def simulate_muscle_dynamics(
    block_pattern: ArrayLike,
    fs: int = 2048,
    tau_mus_up: float = 0.3,
    tau_mus_down: float = 0.3,
) -> NDArray[np.float64]:
    """Simulate respiratory muscle activation from an on/off pattern.

    Smooths ``block_pattern`` with a first-order lag that has separate
    time constants for rising (contraction) and falling (relaxation)
    activation. The output starts at 0 and lags the input by one
    sample.

    Parameters
    ----------
    block_pattern : ArrayLike
        On/off pattern, e.g. from :func:`respiratory_pattern_generator`.
    fs : int, optional
        Sampling rate in Hz. Default is 2048.
    tau_mus_up : float, optional
        Contraction time constant in seconds. Default is 0.3.
    tau_mus_down : float, optional
        Relaxation time constant in seconds. Default is 0.3.

    Returns
    -------
    NDArray[np.float64]
        Muscle activation, same length as ``block_pattern``, between 0
        and 1 for a 0/1 input.
    """
    block_pattern = np.asarray(block_pattern, dtype=np.float64)
    # simulate up- and downslope dynamics of EMG
    muscle_activation = np.zeros(len(block_pattern))
    for i in range(1, len(block_pattern)):
        pat = muscle_activation[i - 1]
        pat_delta = block_pattern[i - 1] - pat
        if pat_delta > 0:
            muscle_activation[i] = pat + ((pat_delta) / (tau_mus_up * fs))
        else:
            muscle_activation[i] = pat + ((pat_delta) / (tau_mus_down * fs))
    return muscle_activation


def evaluate_ventilator_status(
    idx: int,
    y_vent: NDArray[np.float64],
    vent_settings: dict,
    vent_status: dict,
) -> dict:
    """Derive the ventilator status based on its settings.

    Define the ventilator status (active support, sensitive for trigger)
    based on the ventilator settings and ventilator flow.

    Parameters
    ----------
    idx : int
        The index to evaluate the ventilator status
    y_vent : NDArray[np.float64]
        The ventilator pressure, flow and volume
    vent_settings : dict
        The ventilator settings
    vent_status : dict
        The current ventilator status

    Returns
    -------
    vent_status : dict
        The new ventilator status

    """
    if (vent_status["sensitive"] is True) and (
        60 * y_vent[1, idx] > vent_settings["flow_trigger"]
    ):
        vent_status["active"] = True
        vent_status["sensitive"] = False

    if vent_status["active"] and y_vent[1, idx] > vent_status["F_max"]:
        vent_status["p_set"] = vent_settings["dp"]
        vent_status["F_max"] = y_vent[1, idx]
    elif (
        y_vent[1, idx] < vent_settings["flow_cycle"] * vent_status["F_max"]
    ) and vent_status["active"]:
        vent_status["active"] = False
        vent_status["p_set"] = 0
    return vent_status


def simulate_ventilator_data(
    p_mus: ArrayLike,
    fs_vent: int = 100,
    t_occ_bool: ArrayLike | None = None,
    noise_amp: float = 0.0,
    rng: int | Generator | None = None,
    **kwargs,
) -> NDArray[np.float64]:
    """Simulate pressure-support ventilation with occlusion manoeuvres.

    Integrates the single-compartment equation of motion,
    ``flow = (p_support + p_mus - volume / c) / r``, driven by ``p_mus``
    and a pressure-support ventilator. The ventilator triggers when
    flow exceeds ``flow_trigger``, applies ``dp`` above PEEP, and
    cycles off when flow drops below ``flow_cycle`` times the peak
    flow. During an occlusion, flow is zero and airway pressure moves
    towards the negative of the mean ``p_mus`` over the preceding
    0.5 s.

    A pressure noise term is computed but currently scaled by zero, so
    the output is noise-free.

    Parameters
    ----------
    p_mus : ArrayLike
        Respiratory muscle pressure in cmH2O, sampled at ``fs_vent``.
        Positive values drive inspiration.
    fs_vent : int, optional
        Sampling rate in Hz. Default is 100.
    t_occ_bool : ArrayLike | None, optional
        Boolean array, same length as ``p_mus``, True during occlusion
        manoeuvres. Default is None, no occlusions.
    noise_amp : float, optional
        Coefficient for the airway pressure noise. Default is 0.0 (no noise).
    rng : int | numpy.random.Generator | None, optional
        Seed or generator for the random components. Default is None,
        fresh randomness on every call.

    **kwargs
        Override lung mechanics or ventilator settings:

        - c: compliance in L/cmH2O. Default 0.050.
        - r: resistance in cmH2O/(L/s). Default 5.
        - dp: pressure support above PEEP in cmH2O. Default 5.
        - peep: PEEP in cmH2O. Default 5.
        - flow_cycle: cycle-off threshold as a fraction of peak flow.
          Default 0.25.
        - flow_trigger: trigger threshold in L/min. Default 2.
        - tau_dp_up: rise time constant of the support pressure, in
          samples. Default 10.
        - tau_dp_down: fall time constant of the support pressure, in
          samples. Default 5.

    Returns
    -------
    NDArray[np.float64]
        Array of shape ``(3, n_samples)``: airway pressure (cmH2O),
        flow (L/s) and volume (L).

    Raises
    ------
    UserWarning
        If an unknown keyword argument is given (raised as an
        exception).
    """
    p_mus = np.asarray(p_mus, dtype=np.float64)
    rng = np.random.default_rng(rng)

    def _simulate_airway_pressure() -> NDArray[np.float64]:
        # Simulate up- and downslope dynamics of airway pressure

        return noise_amp * pd.Series(
            rng.normal(0, 2, size=(len(p_mus),))
        ).rolling(fs_vent, min_periods=1, center=True).mean().to_numpy(
            dtype=np.float64
        )

    if t_occ_bool is None:
        t_occ_bool = np.zeros(p_mus.shape, dtype=bool)

    t_occ_bool = np.asarray(t_occ_bool, dtype=bool)

    lung_mechanics = {
        key: kwargs.pop(key, DEFAULT_LUNG_MECHANICS[key])
        for key in DEFAULT_LUNG_MECHANICS
    }
    vent_settings = {
        key: kwargs.pop(key, DEFAULT_VENT_SETTINGS[key])
        for key in DEFAULT_VENT_SETTINGS
    }
    if kwargs:
        for key in kwargs:
            msg = f"kwarg `{key}` not available."
            raise UserWarning(msg)

    p_noise_ma = _simulate_airway_pressure()

    p_dp = -p_mus
    y_vent = np.zeros((3, len(p_mus)))
    flow, volume = y_vent[1], y_vent[2]
    vent_status = DEFAULT_VENT_STATUS.copy()
    for i in range(1, len(p_mus)):
        dp_prev = p_dp[i - 1]
        vent_status = evaluate_ventilator_status(
            idx=i - 1,
            y_vent=y_vent,
            vent_settings=vent_settings,
            vent_status=vent_status,
        )
        dp_step = vent_status["p_set"] - (dp_prev + p_noise_ma[i - 1])
        if t_occ_bool[i]:
            vent_status = DEFAULT_VENT_STATUS.copy()

            # Occlusion pressure results into negative airway pressure:
            window = p_mus[max(0, i - fs_vent // 2) : i]
            dp_step = -np.mean(window) - dp_prev
            p_dp[i] = dp_prev + dp_step / (vent_settings["tau_dp_up"])
            # During occlusion manoeuvre: flow and volume are zero
            flow[i] = 0
            volume[i] = 0
        else:
            if (vent_status["p_set"] - dp_prev) > 0:
                p_dp[i] = dp_prev + dp_step / vent_settings["tau_dp_up"]
            else:
                p_dp[i] = dp_prev + dp_step / vent_settings["tau_dp_down"]
            volume_prev = volume[i - 1]
            # Calculate flows and volumes from equation of motion:
            flow[i] = flow_current = (
                (dp_prev + p_mus[i - 1]) - volume_prev / lung_mechanics["c"]
            ) / lung_mechanics["r"]
            volume[i] = volume_prev + flow_current / fs_vent
            if (vent_status["sensitive"] is False) and (flow_current < 0):
                vent_status["sensitive"] = True
                vent_status["F_max"] = 0
    y_vent[0] = vent_settings["peep"] + p_dp

    return y_vent


def simulate_emg(
    muscle_activation: ArrayLike,
    fs_emg: int = 2048,
    emg_amp: float = 5,
    drift_amp: float = 100,
    noise_amp: float = 2,
    rng: int | Generator | None = None,
) -> NDArray[np.float64]:
    """Simulate a raw surface respiratory EMG without ECG.

    The EMG is Gaussian noise modulated by ``muscle_activation``. Two
    components are added: white baseline noise and low-frequency drift
    (white noise low-pass filtered at 0.05 Hz). No ECG is included;
    it can be added to the result separately.

    Parameters
    ----------
    muscle_activation : ArrayLike
        Muscle activation, e.g. from :func:`simulate_muscle_dynamics`.
    fs_emg : int, optional
        Sampling rate in Hz. Default is 2048.
    emg_amp : float, optional
        Approximate RMS of the EMG component at full activation, in uV.
        Default is 5.
    drift_amp : float, optional
        Approximate RMS of the drift, in uV. Default is 100.
    noise_amp : float, optional
        Approximate RMS of the baseline noise, in uV. Default is 2.
    rng : int | numpy.random.Generator | None, optional
        Seed or generator for the random components. Default is None,
        fresh randomness on every call.

    Returns
    -------
    NDArray[np.float64]
        Synthetic EMG, same length as ``muscle_activation``.
    """
    rng = np.random.default_rng(rng)
    muscle_activation = np.asarray(muscle_activation, dtype=np.float64)

    n_samp = len(muscle_activation)
    # make respiratory EMG component
    part_emg = muscle_activation * rng.normal(0, emg_amp, size=(n_samp,))

    # make noise and drift components
    part_noise = rng.normal(0, noise_amp, size=(n_samp,))
    part_drift = np.zeros((n_samp,))

    n_warmup = int(1 / F_HIGH) * fs_emg

    white_noise = rng.normal(0, 1, size=n_samp + n_warmup)
    part_drift = filt.emg_lowpass_butter(white_noise, F_HIGH, fs_emg, order=3)[
        n_warmup:
    ]
    drift_rms = np.sqrt(np.mean(part_drift**2))
    if drift_rms > 0:
        part_drift *= drift_amp / drift_rms

    # mix channels, could be remixed with an ecg
    return part_emg + part_drift + part_noise
