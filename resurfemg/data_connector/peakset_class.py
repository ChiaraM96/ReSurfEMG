"""Data class for storing and processing detected peaks.

Copyright 2022 Netherlands eScience Center and University of Twente.
Licensed under the Apache License, version 2.0. See LICENSE for details.

Provides ``PeaksSet``, which keeps a signal, its time axis and a table
of peaks, and runs on/offset detection and peak quality tests on them.
"""

import warnings
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from resurfemg.postprocessing.event_detection import (
    onoffpeak_baseline_crossing,
    onoffpeak_slope_extrapolation,
)


def _check_array_like(var: Any, var_name: str) -> NDArray[Any]:  # noqa: ANN401
    """Check if the variable is array-like and convert it to a numpy array.

    Args:
        var: The variable to check.
        var_name (str): The name of the variable for error messages.
    """
    if isinstance(var, (str, bytes)) or np.ndim(var) == 0:
        msg = f"Invalid {var_name} type: '{type(var).__name__}'."
        raise TypeError(msg)
    arr = np.asarray(var)
    if arr.ndim != 1:
        msg = f"{var_name} must be 1-D, got shape {arr.shape}."
        raise ValueError(msg)
    return arr


def _check_peak_idxs(
    peak_idxs: ArrayLike | None, n_samples: int
) -> NDArray[np.int_]:
    if peak_idxs is None:
        return np.array([], dtype=int)
    arr = _check_array_like(peak_idxs, "peak_idxs")
    if arr.size == 0:
        return arr.astype(int)
    if not np.issubdtype(arr.dtype, np.integer):
        if np.issubdtype(arr.dtype, np.floating) and np.all(
            arr == np.round(arr)
        ):
            arr = arr.astype(int)  # e.g. [10.0, 50.0]
        else:
            msg = "peak_idxs must be integer sample indices."
            raise TypeError(msg)
    if arr.min() < 0 or arr.max() >= n_samples:
        msg = f"peak_idxs must lie in [0, {n_samples - 1}]."
        raise ValueError(msg)
    return arr


def _update_dataframe(
    dataframe_to_update: pd.DataFrame, new_dataframe: pd.DataFrame
) -> pd.DataFrame:
    if len(new_dataframe) != len(dataframe_to_update):
        msg = (
            f"Expected {len(dataframe_to_update)} rows, one per peak; "
            f"got {len(new_dataframe)}."
        )
        raise ValueError(msg)
    new_dataframe = new_dataframe.set_axis(dataframe_to_update.index)
    if "peak_idx" in new_dataframe and not new_dataframe["peak_idx"].equals(
        dataframe_to_update["peak_idx"]
    ):
        msg = "Mismatched 'peak_idx' between old and new dataframes."
        raise ValueError(msg)
    df_old = dataframe_to_update.drop(
        columns=[c for c in new_dataframe if c in dataframe_to_update]
    )
    return df_old.join(new_dataframe)


class PeaksSet:
    """Store a signal with its detected peaks and their quality tests.

    Peaks are kept in ``peak_df``, one row per peak. Quality tests add
    columns to two companion tables with the same rows:
    ``quality_values_df`` for the measured test values and
    ``quality_outcomes_df`` for the pass/fail outcomes. A peak is
    valid if it passes all tests; :meth:`sanitize` removes invalid
    peaks from all three tables.

    Indexing with a column name returns that column as an array, e.g.
    ``peaks["peak_idx"]``.

    Parameters
    ----------
    signal : np.ndarray | list | tuple
        1-D signal.
    t_data : np.ndarray | list | tuple
        Time axis of ``signal``.
    peak_idxs : np.ndarray | list | tuple | None, optional
        Sample indices of the peaks in ``signal``, as a 1-D array, list
        or tuple. Default is None, no peaks.

    Attributes
    ----------
    signal : np.ndarray
        1-D signal.
    t_data : np.ndarray
        Time axis of ``signal``.
    peak_df : pd.DataFrame
        One row per peak. Always has ``peak_idx``; ``start_idx``,
        ``end_idx`` and ``valid`` are added by :meth:`detect_on_offset`.
    quality_values_df : pd.DataFrame
        One row per peak: ``peak_idx`` plus one column per quality
        test value, see :meth:`update_test_outcomes`.
    quality_outcomes_df : pd.DataFrame
        One row per peak: ``peak_idx`` plus one boolean column per
        quality test, see :meth:`evaluate_validity`.
    time_products : None
        Initialized to None.

    Raises
    ------
    TypeError
        If ``signal``, ``t_data`` or ``peak_idxs`` is not a NumPy array,
        list or tuple.
    ValueError
        If ``peak_idxs`` contains invalid sample indices.
    """

    def __init__(
        self,
        signal: ArrayLike,
        t_data: ArrayLike,
        peak_idxs: ArrayLike | None = None,
    ) -> None:
        """Store the signal and initialize the peak tables.

        See the class docstring for parameters and raised exceptions.
        """
        self.t_data = _check_array_like(t_data, "t_data")
        self.signal = _check_array_like(signal, "signal")

        peak_idxs = _check_peak_idxs(peak_idxs, len(self.signal))

        self.peak_df = pd.DataFrame(
            data=peak_idxs, columns=pd.Index(["peak_idx"])
        )
        self.quality_values_df = pd.DataFrame(
            data=peak_idxs, columns=pd.Index(["peak_idx"])
        )
        self.quality_outcomes_df = pd.DataFrame(
            data=peak_idxs, columns=pd.Index(["peak_idx"])
        )
        self.time_products: NDArray[np.float64] | None = None

    def __len__(self) -> int:
        """Return the number of peaks."""
        return len(self.peak_df)

    def __getitem__(self, key: str) -> NDArray[Any]:
        """Return a column of ``peak_df`` as an array."""
        return self.peak_df[key].to_numpy()

    def __str__(self) -> str:
        """Return ``peak_df`` as a string."""
        return str(self.peak_df)

    def keys(self) -> pd.Index:
        """Return the column names of ``peak_df``."""
        return self.peak_df.keys()

    def to_dict(self, export_time_data: bool = False) -> dict:
        """Convert the PeaksSet object to a dict for JSON serialization."""
        export_dict = {
            "signal": self.signal,
            "peak_df": self.peak_df,
            "quality_values_df": self.quality_values_df,
            "quality_outcomes_df": self.quality_outcomes_df,
            "time_products": self.time_products,
        }
        if export_time_data:
            export_dict["t_data"] = self.t_data
        return export_dict

    def detect_on_offset(
        self,
        baseline: NDArray[np.float64] | None = None,
        method: Literal[
            "default", "baseline_crossing", "slope_extrapolation"
        ] = "default",
        fs: int | None = None,
        slope_window_s: int | None = None,
    ) -> None:
        """Detect the start and end of each peak.

        Adds ``start_idx``, ``end_idx`` and ``valid`` to ``peak_df`` and
        a ``baseline_detection`` column to ``quality_outcomes_df``, then
        updates peak validity with :meth:`evaluate_validity`. See
        :mod:`resurfemg.postprocessing.event_detection` for the
        detection algorithms.

        Parameters
        ----------
        baseline : NDArray[np.float64] | None, optional
            Baseline of ``signal``, same shape. Defaults to zero. Only
            used by ``"baseline_crossing"``.
        method : str, optional
            Detection method: ``"baseline_crossing"``,
            ``"slope_extrapolation"``, or ``"default"`` (same as
            ``"baseline_crossing"``). Default is ``"default"``.
        fs : int | None, optional
            Sampling rate in Hz. Required for ``"slope_extrapolation"``.
        slope_window_s : int | None, optional
            Window for the slope fit, used by ``"slope_extrapolation"``.
            Defaults to ``fs // 5``, i.e. the number of samples for 0.2 s.

        Raises
        ------
        ValueError
            If ``method`` is ``"slope_extrapolation"`` and ``fs`` is None.
        KeyError
            If ``method`` is not recognized.
        """
        if baseline is None:
            baseline = np.zeros(self.signal.shape)

        peak_idxs = self.peak_df["peak_idx"].to_numpy()

        match method:
            case "default" | "baseline_crossing":
                (start_idxs, end_idxs, _, _, valid_list) = (
                    onoffpeak_baseline_crossing(
                        self.signal, baseline, peak_idxs
                    )
                )

            case "slope_extrapolation":
                if fs is None:
                    msg = "Sampling rate is not defined."
                    raise ValueError(msg)

                if slope_window_s is None:
                    # TODO Insert valid default slope window
                    slope_window_s = int(fs // 5)

                (start_idxs, end_idxs, _, _, valid_list) = (
                    onoffpeak_slope_extrapolation(
                        self.signal, fs, peak_idxs, slope_window_s
                    )
                )
            case _:
                msg = "Detection algorithm does not exist."
                raise ValueError(msg)

        self.peak_df["start_idx"] = start_idxs
        self.peak_df["end_idx"] = end_idxs
        quality_outcomes_df = self.quality_outcomes_df
        quality_outcomes_df["baseline_detection"] = valid_list

        self.evaluate_validity(quality_outcomes_df)

    def update_test_outcomes(self, tests_df_new: pd.DataFrame) -> None:
        """Deprecated alias for :meth:`update_test_values`."""  # noqa: D401
        msg = (
            "The method `update_test_outcomes` is deprecated;"
            "use `update_test_values` instead."
        )
        warnings.warn(msg, DeprecationWarning)
        self.update_test_values(tests_df_new)

    def update_test_values(self, tests_df_new: pd.DataFrame) -> None:
        """Add or update quality test values in ``quality_values_df``.

        This function updates the test values, not the pass/fail outcomes;
        use :meth:`evaluate_validity` for those.
        Columns in ``tests_df_new`` replace columns with the same name;
        other columns are added. Rows are matched by position: `tests_df_new`
        must have one row per peak.

        Parameters
        ----------
        tests_df_new : pd.DataFrame
            One row per peak, in the same order as ``peak_df``, with one
            column per test value. May include ``peak_idx``, which must
            then match the existing one.

        Raises
        ------
        ValueError
            If the ``peak_idx`` values do not match, or
            ``tests_df_new`` has fewer rows than there are peaks.
        """
        self.quality_values_df = _update_dataframe(
            self.quality_values_df, tests_df_new
        )

    def evaluate_validity(self, tests_df_new: pd.DataFrame) -> None:
        """Add test outcomes and update which peaks are valid.

        Merges ``tests_df_new`` into ``quality_outcomes_df`` the same way
        :meth:`update_test_outcomes` does for values, then sets
        ``peak_df["valid"]`` to True for peaks that pass all tests.

        Parameters
        ----------
        tests_df_new : pd.DataFrame
            One row per peak, in the same order as ``peak_df``, with a
            ``peak_idx`` column and one boolean column per test.

        Raises
        ------
        ValueError
            If ``tests_df_new`` has no ``peak_idx`` column, or the
            ``peak_idx`` values do not match.
        """
        self.quality_outcomes_df = _update_dataframe(
            self.quality_outcomes_df, tests_df_new
        )
        outcomes = self.quality_outcomes_df.drop(columns="peak_idx")
        passed_tests = np.all(outcomes.to_numpy(), axis=1)
        self.peak_df["valid"] = passed_tests

    def sanitize(self) -> None:
        """Remove invalid peaks from all peak tables.

        Drops rows where ``peak_df["valid"]`` is False from ``peak_df``,
        ``quality_values_df`` and ``quality_outcomes_df``, and resets
        their indices.

        Raises
        ------
        KeyError
            If ``peak_df`` has no ``valid`` column yet, i.e. before
            :meth:`detect_on_offset` or :meth:`evaluate_validity`.
        """
        valid_idxs = self.peak_df["valid"].to_numpy()
        self.peak_df = self.peak_df.loc[valid_idxs].reset_index(drop=True)
        self.quality_outcomes_df = self.quality_outcomes_df.loc[
            valid_idxs
        ].reset_index(drop=True)
        self.quality_values_df = self.quality_values_df.loc[
            valid_idxs
        ].reset_index(drop=True)

    @classmethod
    def from_dict(cls, data: dict) -> "PeaksSet":
        """Load the PeaksSet object from a dictionary."""
        peak_set = cls(
            signal=np.asarray(data["signal"]),
            t_data=np.asarray(data["t_data"]),
        )
        peak_set.peak_df = data["peak_df"]
        peak_set.quality_values_df = data["quality_values_df"]
        peak_set.quality_outcomes_df = data["quality_outcomes_df"]
        peak_set.time_products = data["time_products"]
        return peak_set
