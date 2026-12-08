"""Remove ECG artifacts from EMG signals.

Copyright 2022 Netherlands eScience Center and University of Twente.
Licensed under the Apache License, version 2.0. See LICENSE for details.

Detect ECG peaks, then remove them by gating (replacing the samples
around each peak) or by stationary wavelet denoising.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pywt
import scipy

import resurfemg.preprocessing.filtering as filt
from resurfemg.preprocessing import envelope as evl

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

# Gate fill method constants (avoid magic-number comparisons)
# 0: filled with zeros, 1: interpolation, 2: prior-window mean, 3: RMS running average
_GATE_FILL_ZEROS = 0
_GATE_FILL_INTERP = 1
_GATE_FILL_PRIOR_MEAN = 2
_GATE_FILL_RMS = 3


def detect_ecg_peaks(
    ecg_raw: ArrayLike,
    fs: int,
    peak_fraction: float = 0.4,
    peak_width_s: int | None = None,
    peak_distance: int | None = None,
    bp_filter: bool = True,
) -> NDArray[np.intp]:
    """Detect ECG R-peaks in an ECG or EMG signal.

    The signal is optionally band-pass filtered (1 Hz to 500 Hz, or to
    95 % of the Nyquist frequency if lower), converted to an RMS
    envelope with a 5 ms window, and searched for peaks with
    :func:`scipy.signal.find_peaks`.

    Parameters
    ----------
    ecg_raw : ArrayLike
        1-D ECG, or EMG containing ECG artifacts.
    fs : int
        Sampling rate in Hz.
    peak_fraction : float, optional
        Minimum peak height, as a fraction of the range between the 1st
        and 99th percentile of the envelope. Default is 0.4.
    peak_width_s : int | None, optional
        Minimum peak width in samples, despite the name. Default is
        None, which uses ``fs // 1000`` (about 1 ms).
    peak_distance : int | None, optional
        Minimum distance between peaks in samples. Default is None,
        which uses ``fs // 3`` (about 0.33 s, i.e. at most 180 bpm).
    bp_filter : bool, optional
        If True, band-pass filter before detection. Default is True.

    Returns
    -------
    NDArray[np.intp]
        Sample indices of the detected peaks.
    """
    if peak_width_s is None:
        peak_width_s = fs // 1000

    if peak_distance is None:
        peak_distance = fs // 3

    ecg_raw = np.asarray(ecg_raw)
    if bp_filter:
        lp_cf = min([500, 0.95 * fs / 2])
        ecg_filt = filt.emg_bandpass_butter(
            ecg_raw, high_pass=1, low_pass=lp_cf, fs_emg=fs
        )
        ecg_rms = evl.full_rolling_rms(ecg_filt, fs // 200)
    else:
        ecg_rms = evl.full_rolling_rms(ecg_raw, fs // 200)
    max_ecg_rms = np.percentile(ecg_rms, 99)
    min_ecg_rms = np.percentile(ecg_rms, 1)
    peak_height = peak_fraction * (max_ecg_rms - min_ecg_rms)

    ecg_peak_idxs, _ = scipy.signal.find_peaks(
        ecg_rms, height=peak_height, width=peak_width_s, distance=peak_distance
    )

    return ecg_peak_idxs


def _windowed_masked_mean(
    source: np.ndarray, starts: np.ndarray, width: int, max_sample: int
) -> np.ndarray:
    """Windowed masked mean.

    Mean over [start, start + width) windows of `source`, ignoring both
    out-of-bounds positions and NaN values via a MaskedArray. Fully-empty
    windows return NaN.

    Args:
        source (numpy.ndarray): 1D array to window over.
        starts (numpy.ndarray): Window start index per row.
        width (int): Window length.
        max_sample (int): Length of source (out-of-bounds bound).

    Returns:
        numpy.ndarray: Per-window mean, NaN where the window is fully masked.
    """
    idx = starts[:, None] + np.arange(width)  # (K, width)
    oob = (idx < 0) | (idx >= max_sample)
    vals = source[np.clip(idx, 0, max_sample - 1)]
    masked = np.ma.array(vals, mask=oob | np.isnan(vals))
    return masked.mean(axis=1).filled(np.nan)  # (K,)


def _get_emg_raw_gated_rms(
    emg_raw_gated: np.ndarray, gate_mask: np.ndarray, gate_width: int
) -> np.ndarray:
    # define this helper for reusability as it's used in both RMS and quadratic methods
    emg_raw_gated_base = copy.deepcopy(emg_raw_gated)
    emg_raw_gated_base[gate_mask] = np.nan
    return evl.full_rolling_rms(emg_raw_gated_base, gate_width)


def _gate_fill_interp(
    k_start: np.ndarray,
    emg_raw_gated: np.ndarray,
    gated_idx: np.ndarray,
    peaks: np.ndarray,
    half_gate_width: int,
    gate_width: int,
    max_sample: int,
) -> np.ndarray:
    if gated_idx.size == 0:
        return emg_raw_gated

    pre_idx = peaks - half_gate_width - 1
    post_idx = peaks + half_gate_width + 1
    pre_in = (pre_idx >= 0) & (pre_idx < max_sample)
    post_in = (post_idx >= 0) & (post_idx < max_sample)
    pre_val = np.where(pre_in, emg_raw_gated[np.clip(pre_idx, 0, max_sample - 1)], 0.0)
    post_val = np.where(
        post_in, emg_raw_gated[np.clip(post_idx, 0, max_sample - 1)], 0.0
    )

    owner = np.clip(
        np.searchsorted(k_start, gated_idx, side="right") - 1, 0, len(peaks) - 1
    )
    frac = (gated_idx - peaks[owner] + half_gate_width) / float(gate_width)
    emg_raw_gated[gated_idx] = (1.0 - frac) * pre_val[owner] + frac * post_val[owner]
    return emg_raw_gated


def _gate_fill_prior_mean(
    emg_raw: np.ndarray,
    emg_raw_gated: np.ndarray,
    gated_idx: np.ndarray,
    k_start: np.ndarray,
    peaks: np.ndarray,
    half_gate_width: int,
    gate_width: int,
    max_sample: int,
) -> np.ndarray:
    prior_start = peaks - half_gate_width * 3
    clamped = prior_start < 0
    prior_means = _windowed_masked_mean(emg_raw, prior_start, gate_width, max_sample)
    post_means = _windowed_masked_mean(
        emg_raw, peaks + half_gate_width, gate_width, max_sample
    )
    fill_means = np.where(clamped, post_means, prior_means)

    owner = np.clip(
        np.searchsorted(k_start, gated_idx, side="right") - 1, 0, len(peaks) - 1
    )
    emg_raw_gated[gated_idx] = fill_means[owner]
    return emg_raw_gated


def _gate_fill_rms(
    emg_raw_gated: np.ndarray,
    gate_mask: np.ndarray,
    gated_idx: np.ndarray,
    gate_width: int,
    max_sample: int,
) -> np.ndarray:
    emg_raw_gated_rms = _get_emg_raw_gated_rms(emg_raw_gated, gate_mask, gate_width)

    w = max(1, 2 * int(1.5 * gate_width) + 1)
    closed = "neither" if gate_width % 2 == 0 else "left"
    local_mean = (
        pd.Series(emg_raw_gated_rms)
        .rolling(window=w, min_periods=1, center=True, closed=closed)
        .mean()
        .values
    )

    fill_vals = np.asarray(local_mean[gated_idx])
    interp_mask = np.isnan(fill_vals)
    emg_raw_gated[gated_idx[~interp_mask]] = fill_vals[~interp_mask]

    return _interp_missing_samples(emg_raw_gated, interp_mask, gated_idx, max_sample)


def _interp_missing_samples(
    emg_raw_gated: np.ndarray,
    interp_mask: np.ndarray,
    sample_idxs: np.ndarray,
    max_sample: int,
) -> np.ndarray:
    interpolate_samples = sample_idxs[interp_mask]
    if interpolate_samples.size == 0:
        return emg_raw_gated

    # Boundary handling: pin a gated endpoint to 0 and PROMOTE it to an anchor
    # (drop it from the interpolation targets) so interior samples ramp from 0,
    # instead of being overwritten and flat-clamped to the first interior value.
    if interpolate_samples[0] == 0:
        emg_raw_gated[0] = 0.0
        interpolate_samples = interpolate_samples[1:]
    if interpolate_samples.size and interpolate_samples[-1] == max_sample - 1:
        emg_raw_gated[-1] = 0.0
        interpolate_samples = interpolate_samples[:-1]
    if interpolate_samples.size == 0:
        return emg_raw_gated

    x_samp = np.arange(max_sample)
    other_mask = ~np.isin(x_samp, interpolate_samples)
    if not other_mask.any():  # no anchors left to interpolate from
        return emg_raw_gated

    emg_raw_gated[interpolate_samples] = np.interp(
        interpolate_samples, x_samp[other_mask], emg_raw_gated[other_mask]
    )
    return emg_raw_gated


def gating(
    emg_raw: ArrayLike,
    peak_idxs: ArrayLike,
    gate_width: int = 205,
    method: int = 1,
) -> NDArray[np.float64]:
    """Remove ECG peaks from an EMG signal by gating.

    Replaces a window of ``gate_width`` samples around each peak in
    ``peak_idxs``. Odd widths are centred on the peak; even widths put
    the peak just left of centre. The gated samples are filled with
    one of these methods:

    - 0: zeros.
    - 1 (default): linear interpolation between the
      samples just before and after the gate.
    - 2: mean of a ``gate_width`` window
      ending at the gate, or starting after it if there is no room
      before the gate.
    - 3: local average of the RMS
      envelope of the non-gated signal over about three gate widths,
      interpolated where no envelope value is available. Overlapping
      gates are merged. Filled samples are positive envelope values,
      not EMG-like, so that a later RMS envelope stays continuous
      across the gate.

    Parameters
    ----------
    emg_raw : ArrayLike
        1-D EMG signal.
    peak_idxs : ArrayLike
        Sample indices of the peaks to gate, in any order.
    gate_width : int, optional
        Gate width in samples. Default is 205 (0.1 s at 2048 Hz).
    method : int, optional
        Fill method, one of the values 0-3 above. Default is 1.

    Returns
    -------
    NDArray[np.float64]
        Gated signal, same length as ``emg_raw``. The input is not modified.

    Raises
    ------
    ValueError
        If ``method`` is not a valid fill method.
    """
    emg_raw = np.asarray(emg_raw)
    # all methods require the gate mask, so we can compute it here to avoid rewriting the same logic in each method
    peaks = np.sort(np.asarray(peak_idxs))
    emg_raw_gated = copy.deepcopy(emg_raw)
    max_sample = emg_raw_gated.shape[0]
    # the half_gate_width is computed via integer division for methods 0, 1, and 2,
    # but via float division for methods 3 and 4. The rest of the mask computation is identical for all methods.
    half_gate_width = gate_width / 2 if method is _GATE_FILL_RMS else gate_width // 2
    k_start = np.clip(peaks - half_gate_width, 0, max_sample).astype(int)
    k_end = np.clip(peaks + half_gate_width, 0, max_sample).astype(int)
    delta = np.zeros(max_sample + 1, dtype=np.int64)
    np.add.at(delta, k_start, 1)  # +1 entering each gate
    np.add.at(delta, k_end, -1)  # -1 leaving each gate
    gate_mask = np.cumsum(delta)[:max_sample] > 0

    # Each method gets its own helper function to improve code readability
    # and reduce the complexity of the main gating function.
    if method == _GATE_FILL_ZEROS:  # 0
        emg_raw_gated[gate_mask] = 0
        return emg_raw_gated

    # again, this is a common step for all non-zero methods, so we can compute it once here.
    gated_idx = np.nonzero(gate_mask)[0]

    if method == _GATE_FILL_INTERP:  # 1
        emg_raw_gated = _gate_fill_interp(
            k_start,
            emg_raw_gated,
            gated_idx,
            peaks,
            int(half_gate_width),
            gate_width,
            max_sample,
        )
    elif method == _GATE_FILL_PRIOR_MEAN:  # 2
        emg_raw_gated = _gate_fill_prior_mean(
            emg_raw,
            emg_raw_gated,
            gated_idx,
            k_start,
            peaks,
            int(half_gate_width),
            gate_width,
            max_sample,
        )
    elif method == _GATE_FILL_RMS:  # 3
        emg_raw_gated = _gate_fill_rms(
            emg_raw_gated, gate_mask, gated_idx, gate_width, max_sample
        )
    else:
        msg = f"Invalid method {method}."
        raise ValueError(msg)

    return emg_raw_gated


def wavelet_denoising(
    emg_raw: ArrayLike,
    ecg_peak_idxs: ArrayLike,
    fs: int,
    hard_thresholding: bool = True,
    n: int = 4,
    wavelet_type: str = "db2",
    fixed_threshold: float = 4.5,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.bool_],
]:
    """Remove ECG from an EMG signal with stationary wavelet denoising.

    Python port of the MATLAB implementation by Jan Graßhoff (see
    Notes).

    The zero-padded signal is decomposed with the stationary
    wavelet transform (SWT). In each detail level, coefficients below
    ``fixed_threshold`` times the local noise level are set to zero
    (hard) or shrunk towards zero (soft), keeping the large ECG
    coefficients. The noise level is estimated per sample as the
    rolling median absolute coefficient over 15 s, divided by 0.6745,
    excluding a 0.1 s gate around each ECG peak. The thresholded
    decomposition, including the unthresholded approximation, is
    reconstructed as an ECG estimate and subtracted from ``emg_raw``.

    ``emg_raw`` should already be free of baseline wander, powerline
    interference and aliasing. Recordings must be at least 7.5 s long.

    Parameters
    ----------
    emg_raw : ArrayLike
        1-D EMG signal.
    ecg_peak_idxs : ArrayLike
        Sample indices of the ECG R-peaks, e.g. from
        :func:`detect_ecg_peaks`.
    fs : int
        Sampling rate in Hz.
    hard_thresholding : bool, optional
        True for hard thresholding, False for soft. Default is True.
    n : int, optional
        Number of decomposition levels. Default is 4.
    wavelet_type : str, optional
        Wavelet name accepted by :func:`pywt.swt`. Default is ``"db2"``.
    fixed_threshold : float, optional
        Threshold as a multiple of the estimated noise standard
        deviation. Default is 4.5.

    Returns
    -------
    emg_clean : NDArray[np.float64]
        EMG with the ECG estimate subtracted, same length as
        ``emg_raw``.
    wav_dec : NDArray[np.float64]
        SWT coefficients of the zero-padded ``emg_raw``, shape
        ``(n + 1, n_padded)``: detail levels ``n`` down to 1, then the
        level-1 approximation.
    thresholds : NDArray[np.float64]
        Threshold per level and sample, shape ``(n + 1, len(emg_raw))``,
        in the same row order as ``wav_dec``. The last row is zero.
    gate_bool_array : NDArray[np.bool_]
        True for samples within the 0.1 s gates around ECG peaks.

    Notes
    -----
    Copyright 2019 Institute for Electrical Engineering in Medicine,
    University of Luebeck
    Jan Graßhoff

    Permission is hereby granted, free of charge, to any person obtaining a
    copy of this software and associated documentation files (the "Software"),
    to deal in the Software without restriction, including without limitation
    the rights to use, copy, modify, merge, publish, distribute, sublicense,
    and/or sell copies of the Software, and to permit persons to whom the
    Software is furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included
    in all copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
    OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
    FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
    DEALINGS IN THE SOFTWARE.
    """
    ecg_peak_idxs = np.asarray(ecg_peak_idxs, dtype=int)
    emg_raw = np.asarray(emg_raw, dtype=float)

    def estimate_noise(
        signal: NDArray[np.float64], window_length: int
    ) -> NDArray[np.float64]:
        """Estimate noise level.

        Parameters
        ----------
        signal : NDArray[np.float64]
            wavelet-decomposed signal
        window_length : int
            window length for noise estimation

        Returns
        -------
        std_estimated: NDArray[np.float64]
            estimated noise level

        """
        nb_level = signal.shape[0]
        std_estimated = np.zeros(signal.shape)

        for k in range(nb_level):
            # Estimate std from MAD: std ~ MAD/0.6745
            std_estimated[k, :] = (
                pd.Series(np.abs(signal[k, :]))
                .rolling(window=window_length, min_periods=1, center=True)
                .median()
                .to_numpy(dtype=float)
                / 0.6745
            )

            # Correct on- and offset effects
            std_estimated[k, : window_length // 2] = std_estimated[
                k, window_length // 2
            ]
            std_estimated[k, -window_length // 2 :] = std_estimated[
                k, -window_length // 2
            ]
        return std_estimated

    def get_gate_windows(
        rpeak_bool_vec: NDArray[np.bool_], window_length: int
    ) -> NDArray[np.bool_]:
        """Generate gate windows for the peaks.

        Parameters
        ----------
        rpeak_bool_vec : NDArray[np.bool_]
            1-D boolean array, True at R-peak locations.
        window_length : int
            number of samples to gate around peaks

        Returns
        -------
        gate_windows: NDArray[np.bool_]
            1D boolean array, where gated samples == 1

        """
        window_length = int(np.floor(window_length / 2) * 2)
        rpeak_idxs = np.where(rpeak_bool_vec == 1)[0]

        gate_windows = np.zeros_like(rpeak_bool_vec)
        for _, rpeak_idx in enumerate(rpeak_idxs):
            gate_windows[
                max(rpeak_idx - window_length // 2, 0) : min(
                    rpeak_idx + window_length // 2, len(rpeak_bool_vec)
                )
            ] = 1

        return gate_windows

    def threshold_wavelets(
        data: NDArray[np.float64],
        hard_thresholding: bool,
        threshold: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Apply thresholding to data based on 'soft' or 'hard' option.

        Parameters
        ----------
        data : NDArray[np.float64]
            input data
        hard_thresholding : bool, default=True
            True: hard (default), False: soft
        threshold : NDArray[np.float64]
            Threshold per sample.

        Returns
        -------
        data: NDArray[np.float64]
            data: thresholded data

        """
        if hard_thresholding is True:
            # Hard thresholding
            data[np.abs(data) < threshold] = 0
        elif hard_thresholding is False:
            # Soft thresholding
            data = np.sign(data) * np.maximum(np.abs(data) - threshold, 0)
        return data

    # Calculate gate windows
    r_peak_bool = np.zeros(emg_raw.shape)
    r_peak_bool[ecg_peak_idxs] = 1
    gate_bool_array = get_gate_windows(r_peak_bool, fs // 10)

    # Signal Extension by zero padding
    pow_2_n = 2**n
    n_samp = len(emg_raw)
    n_samp_extended = int(np.ceil(n_samp / pow_2_n) * pow_2_n)
    zero_padding = np.zeros(n_samp_extended - n_samp)
    emg_raw_zero_padded = np.concatenate((emg_raw, zero_padding))
    gate_bool_array = np.concatenate((gate_bool_array, zero_padding))

    # Wavelet decomposition of emg_raw using Stationary Wavelet Transform (SWT)
    wav_dec = pywt.swt(emg_raw_zero_padded, wavelet_type, level=n)
    wav_dec_unpacked = np.array([[subband[0], subband[1]] for subband in wav_dec])
    swc = np.vstack((wav_dec_unpacked[:, 1, :], wav_dec_unpacked[n - 1, 0, :]))

    # Gate out R-peaks in wavelet subbands
    wav_dec_gated = np.array(swc)
    wav_dec_gated[:, gate_bool_array == 1] = np.nan

    # Custom threshold coefficients
    window_length = 15 * fs
    s = estimate_noise(wav_dec_gated[:-1], window_length)

    thresholds = np.zeros_like(swc)
    wxd = np.array(wav_dec_unpacked)

    for k in range(n):
        threshold = fixed_threshold * s[k, :]
        thresholds[k, :] = threshold
        wxd[k, 1, :] = threshold_wavelets(
            wav_dec_unpacked[k, 1, :], hard_thresholding, threshold
        )

    # # Wavelet reconstruction
    ecg_reconstructd = pywt.iswt([tuple(subband) for subband in wxd], wavelet_type)

    # Return results
    wav_dec = np.array(swc)
    ecg_reconstructd = ecg_reconstructd[:n_samp]
    thresholds = thresholds[:, :n_samp]
    gate_bool_array = gate_bool_array[:n_samp]
    emg_clean = emg_raw - ecg_reconstructd

    return emg_clean, wav_dec, thresholds, gate_bool_array
