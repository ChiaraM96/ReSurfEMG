"""Standardized EMG file type converters.

Copyright 2022 Netherlands eScience Center and University of Twente
Licensed under the Apache License, version 2.0. See LICENSE for details.

This file contains standardized functions to work with various EMG file types
from various hardware/software combinations, and convert them down to
an array that can be further processed with other modules.
"""

from __future__ import annotations

import logging
import platform
import re
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, cast

import numpy as np
import pandas as pd
import scipy.io as sio

from resurfemg.data_connector.tmsisdk_lite import Poly5Reader

if platform.system() == "Windows":
    from resurfemg.data_connector.adicht_reader import AdichtReader

if TYPE_CHECKING:
    from numpy.typing import NDArray

PATH_LIKE = str | Path


logger = logging.getLogger(__name__)


def load_poly5(
    file_path: PATH_LIKE, verbose: bool = True
) -> tuple[pd.DataFrame, dict]:
    """Load a .Poly5 file as a pandas DataFrame and extract metadata.

    This function loads a .Poly5 file and returns the data as a pandas
    DataFrame. The function also returns metadata such as the sampling rate,
    loaded channels, and units.

    Parameters
    ----------
    file_path : Path | str
        Path to the .Poly5 file to be loaded.
    verbose : bool, optional, default = True
        If True, print verbose output. Defaults to True.

    Returns
    -------
    data_df : pandas.DataFrame
        The loaded data as a pandas DataFrame.
    metadata : dict
        Metadata of the loaded data.

    """
    if verbose:
        logger.info("Loading .Poly5 ...")
    poly5_data = Poly5Reader(file_path, verbose=verbose)
    if verbose:
        logger.info("Loaded .Poly5, extracting data ...")
    n_samples = poly5_data.num_samples
    loaded_data = poly5_data.samples[:, :n_samples]
    metadata = {}
    metadata["fs"] = poly5_data.sample_rate
    metadata["labels"] = list(poly5_data.ch_names)
    metadata["units"] = list(poly5_data.ch_unit_names)
    data_df = pd.DataFrame(np.asarray(loaded_data.T), columns=metadata["labels"])
    if verbose:
        logger.info("Loading data completed")

    return data_df, metadata


def load_mat(
    file_path: PATH_LIKE,
    key_name: str | None = None,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Load a .mat file as a pandas DataFrame and extract metadata.

    This function loads a .mat file and returns the data as a pandas
    DataFrame. The function also returns metadata such as the sampling rate,
    loaded channels, and units.

    Parameters
    ----------
    file_path : Path or str
        Path to the file to be loaded
    key_name : str | None, optional
        Key name for .mat files. Default is None, which raises an
        error.
    verbose : bool, optional, default = True
        Print verbose output (Default value = True)


    Returns
    -------
    data_df : pandas.DataFrame
        The loaded data as a pandas DataFrame.
    metadata : dict
        Metadata of the loaded data.

    """
    if verbose:
        logger.info("Loading .mat ...")
    mat_dict = sio.loadmat(file_path, mdict=None, appendmat=False)
    if verbose:
        logger.info("Loaded .mat, extracting data ...")
    if isinstance(key_name, str):
        loaded_data = mat_dict[key_name]
        if loaded_data.shape[0] > loaded_data.shape[1]:
            loaded_data = np.rot90(loaded_data)
            if verbose:
                logger.info("Transposed loaded data.")
        data_df = pd.DataFrame(loaded_data.T)
        logger.info("Loading data completed")
    else:
        msg = "No key_name provided."
        raise TypeError(msg)

    return data_df, {}


def load_csv(
    file_path: PATH_LIKE, force_col_reading: bool, verbose: bool = True
) -> tuple[pd.DataFrame, dict]:
    """Load a .csv file as a pandas DataFrame and extract metadata.

    This function loads a .csv file and returns the data as a pandas
    DataFrame. The function also returns metadata such as the loaded channels.

    Parameters
    ----------
    file_path : Path or str
        Path to the file to be loaded
    force_col_reading : bool
        Force column reading for row based .csv files
    verbose : bool, optional, default = True
        Print verbose output (Default value = True)

    Returns
    -------
    data_df : pandas.DataFrame
        The loaded data as a pandas DataFrame.
    metadata : dict
        Metadata of the loaded data.
    """

    def has_header(file_path: str, nrows: int = 20) -> bool:
        df = pd.read_csv(file_path, header=None, nrows=nrows)
        df_header = pd.read_csv(filepath_or_buffer=file_path, nrows=nrows)
        return tuple(df.dtypes) != tuple(df_header.dtypes)

    def chech_row_wise(file_path: str, nrows: int = 20) -> bool:
        with Path(file_path).open("r") as f:
            n_lines = sum(1 for _ in f)

        with Path(file_path).open("r") as f:
            col_lg_row = 0
            i = 0
            for i, line in enumerate(f):
                if len(line) > n_lines:
                    col_lg_row += 1
                if i > nrows or col_lg_row > nrows:
                    break
            return not (col_lg_row > nrows // 2 or col_lg_row == n_lines)

    if verbose:
        logger.info("Loading .csv ...")
    row_wise = chech_row_wise(file_path, nrows=20)
    if (row_wise is False) and (force_col_reading is not True):
        msg = [
            "The provided .csv is row based. ",
            "This could yield significant loading durations.",
            "If you want to proceed, set force_col_reading=True",
        ]
        raise UserWarning(msg)

    metadata = {}
    if verbose:
        logger.info("Loaded .csv, extracting data ...")
    if row_wise and has_header(file_path):
        data_df = pd.read_csv(file_path)
        metadata["labels"] = data_df.columns.values
    else:
        csv_data = pd.read_csv(file_path, header=None)
        data_df = pd.DataFrame(csv_data.to_numpy())
    logger.info("Loading data completed")

    return data_df, metadata


def load_npy(
    file_path: PATH_LIKE, verbose: bool = True
) -> tuple[pd.DataFrame, dict]:
    """Load a .npy file and returns the data as a numpy array.

    Parameters
    ----------
    file_path : Path or str
        Path to the file to be loaded
    verbose : bool, optional
        Print verbose output (Default value = True)

    Returns
    -------
    data_df : pandas.DataFrame
        The loaded data as a pandas DataFrame.
    metadata : dict
        Metadata of the loaded data.

    """
    logger.info("Loaded .npy, extracting data ...")
    np_data = np.load(file_path)
    if np_data.shape[0] > np_data.shape[1]:
        np_data = np.rot90(np_data)
        if verbose:
            logger.info("Transposed loaded data.")
    data_df = pd.DataFrame(np_data)
    metadata = {}

    return data_df, metadata


def load_adicht(
    file_path: PATH_LIKE,
    record_idx: int,
    channel_idxs: list[int] | None = None,
    resample_channels: dict[int, int] | None = None,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Load a .adicht file and returns the data as a numpy array.

    Parameters
    ----------
    file_path : Path or str
        Path to the file to be loaded
    record_idx : int
        Index of the record to be loaded
    channel_idxs : list[int], optional
        List of channel indices to be loaded. Defaults to all channels.
    resample_channels : dict[int, int], optional
        Dictionary mapping channel indices to their new sampling rates.
        If None, no resampling is performed. Defaults to None.
    verbose : bool, optional, default = True
        Print verbose output (Default value = True)

    Returns
    -------
    data_df : pandas.DataFrame
        The loaded data as a pandas DataFrame.
    metadata : dict
        The extracted metadata.
    """
    if platform.system() != "Windows":
        msg = "AdichtReader only availabe on Windows."
        raise OSError(msg)

    if verbose:
        logger.info("Loading .adicht ...")

    # Extract the data
    if verbose:
        logger.info("Loaded .adicht, extracting data ...")
    adicht_data = AdichtReader(  # pyright: ignore[reportPossiblyUnboundVariable]
        str(file_path)
    )
    if verbose:
        adicht_data.print_metadata()
    adi_meta = adicht_data.generate_metadata()
    if channel_idxs is None:
        channel_idxs = list(adicht_data.channel_map.keys())
    fs_sel = [adi_meta[idx]["fs"][0] for idx in channel_idxs]
    if len(set(fs_sel)) > 1:
        warnings.warn("""\nMultiple sampling rates detected, which cannot be parsed into
            one numpy array. Please specify the channel_idxs to select a
            subset of channels with the same sampling rate or resample
            channels with the resample_channels argument.\n""")
        max_fs = max(fs_sel)
        channel_idxs = [i for i, fs in enumerate(fs_sel) if fs == max_fs]

    data_df, fs_emg = adicht_data.extract_data(
        channel_idxs=channel_idxs,
        record_idx=record_idx,
        resample_channels=resample_channels,
    )
    metadata = {
        "fs": fs_emg,
        "channel_idxs": channel_idxs,
        "labels": adicht_data.get_labels(channel_idxs),
        "units": adicht_data.get_units(channel_idxs, record_idx),
        "record_id": record_idx,
    }
    if verbose:
        logger.info("Loading data completed")

    return data_df, metadata


def load_biopac_txt(
    path: str,
    verbose: bool = True,  # noqa: ARG001
) -> tuple[pd.DataFrame, dict]:
    """Load a Biopac/AcqKnowledge tab-delimited ``.txt`` export.

    The header looks like::
        Paw_EMG.gtl
        0.5 msec/sample
        3 channels
        Paw - TSD104A - Blood Pressure, DA100C
        cmH2O
        EMGdi - EMG100C
        mV
        EMGps - EMG100C
        mV
        CH1<TAB>CH2<TAB>CH3
        3571881<TAB>3571887<TAB>3571887
        <numeric data rows...>

    i.e. a title line, a ``msec/sample`` sampling-interval line, a
    ``N channels`` line, then two lines per channel (label, unit), a ``CHn``
    column header, a per-channel sample-count row, and finally the samples.
    Returns the same ``(array, dataframe, metadata)``-shaped dict as
    :meth:`ReSurfEMG.load`, with ``array`` channel-major
    ``(n_channels, n_samples)`` and ``metadata["fs"]`` populated.

    Fluxmed header:
        FluxView - FluxMed acquisition system
        Signal file
        Serial Number	:
        SW version:	1.35h-OX-CO2	File version:	1.15
        Sampling rate:	256 Hz
        Time	Flow	Volume	Paw	Pes	Ptpulm	Pga	Ptdiaf	CO2
        Sec	l/min	ml	cmH2O	cmH2O	cmH2O	cmH2O	cmH2O	mmHg
            <numeric data rows...>

    """
    with Path.open(Path(path), encoding="utf-8", errors="replace") as handle:
        header: list[str] = [handle.readline().rstrip("\n") for _ in range(7)]

    recording_name = header[0].strip()
    if "EMG" in recording_name:
        time_delta, time_unit = (
            float(header[1].split()[0]),
            header[1].split()[1],
        )
        fs = (
            1000.0 / time_delta
            if time_unit.lower() == "msec/sample"
            else 1.0 / time_delta
        )
        n_channels = int(header[2].split()[0])

        labels: list[str] = []
        units: list[str] = []
        with Path.open(
            Path(path), encoding="utf-8", errors="replace"
        ) as handle:
            for _ in range(3):
                handle.readline()
            for _ in range(n_channels):
                label_line = handle.readline().rstrip("\n")
                unit_line = handle.readline().rstrip("\n")
                # "Paw - TSD104A - Blood Pressure, DA100C" -> "Paw"
                labels.append(label_line.split(" - ")[0].strip())
                units.append(unit_line.strip())
            column_header = [
                name.strip()
                for name in handle.readline().rstrip("\n").split("\t")
            ]
        skiprows = 3 + 2 * n_channels + 2
        decimal = "."
        first_column = column_header[0] if column_header else ""
        has_time_column = bool(
            first_column
        ) and not first_column.upper().startswith("CH")
        first_channel_column = 1 if has_time_column else 0
    else:
        fs = float(header[4].split()[2])
        n_channels = len(header[5].split())
        column_header = labels = [
            name.strip() for name in header[5].split()
        ]  # first column is time
        units = [name.strip() for name in header[6].split()]
        decimal = ","
        skiprows = 7
        first_channel_column = 0
        has_time_column = False
        first_column = 0

    # 3 title/rate/channel lines + 2 lines per channel + column-header row
    # + per-channel sample-count row precede the numeric samples.
    dataframe = pd.read_csv(
        path,
        sep="\t",
        skiprows=skiprows,
        names=labels,
        usecols=range(first_channel_column, first_channel_column + n_channels),
        engine="c",
        decimal=decimal,
    )

    metadata = {
        "fs": fs,
        "labels": labels,
        "units": units,
        "file_name": Path(path).name,
        "file_dir": str(Path(path).parent),
        "file_extension": "txt",
        "recording_name": recording_name,
    }
    if has_time_column:
        metadata["skipped_time_column"] = first_column
    return dataframe, metadata


def _load_by_extension(
    file_path: PATH_LIKE,
    file_ext: str,
    file_extension: str,
    verbose: bool,
    kwargs: dict,
) -> tuple[pd.DataFrame, dict]:
    loaders = {
        "poly5": load_poly5,
        "mat": lambda fp, v: load_mat(fp, kwargs.get("key_name", ""), v),
        "csv": lambda fp, v: load_csv(fp, kwargs.get("force_col_reading", False), v),
        "npy": load_npy,
        "txt": load_biopac_txt,
    }
    if file_ext in loaders:
        return loaders[file_ext](file_path, verbose)
    if file_ext.startswith("adi"):
        return load_adicht(
            file_path,
            record_idx=kwargs.get("record_idx", 0),
            channel_idxs=kwargs.get("channel_idxs"),
            resample_channels=kwargs.get("resample_channels"),
            verbose=verbose,
        )
    msg = f"No methods available for file extension {file_extension}."
    raise UserWarning(msg)


def _rename_channels(
    data_df: pd.DataFrame, kwargs: dict, verbose: bool
) -> pd.DataFrame:
    labels = kwargs.get("labels")
    if isinstance(labels, list) and len(labels) == data_df.shape[1]:
        if not all(isinstance(channel, str) for channel in labels):
            msg = "All channel names should be str"
            raise TypeError(msg)
        if len(labels) != len(set(labels)):
            msg = "Channel names should be unique"
            raise UserWarning(msg)
        if verbose:
            logger.info(
                "Renamed channels: %s", list(zip(data_df.columns, labels, strict=False))
            )
        data_df.columns = labels
    return data_df


def _select_channels(
    data_df: pd.DataFrame, metadata: dict, kwargs: dict, verbose: bool
) -> pd.DataFrame:
    channel_idxs = kwargs.get("channel_idxs", list(range(data_df.shape[1])))
    if not all(
        isinstance(idx, int) and 0 <= idx < data_df.shape[1] for idx in channel_idxs
    ):
        msg = "channel_idxs should be a list of ints"
        raise TypeError(msg)
    data_df = cast("pd.DataFrame", data_df.iloc[:, channel_idxs])
    metadata["channel_idxs"] = channel_idxs
    for item in ["labels", "units"]:
        if item in metadata:
            metadata[item] = [metadata[item][idx] for idx in channel_idxs]
    if verbose:
        logger.info("Selected channels: %s", channel_idxs)
    return data_df


def load_file(
    file_path: PATH_LIKE,
    verbose: bool = True,
    **kwargs: dict,
) -> tuple[NDArray[np.float64], pd.DataFrame, dict]:
    """Load data from a given file path as a numpy array.

    This function loads a file from a given path and returns the data as a
    numpy array.

    The loader is chosen by file extension: ``.poly5``, ``.mat``,
    ``.csv``, ``.npy``, ``.adi*`` (ADInstruments) or ``.txt``
    (Biopac/FluxMed export). Channels can be renamed with ``labels``
    and, except for ``.adi*`` files, selected with ``channel_idxs``.
    A warning is printed if ``fs``, ``labels`` or ``units`` could not
    be read from the file.

    Parameters
    ----------
    file_path : Path or str
        Path to the file to be loaded.
    verbose : bool, optional, default=True
        If True, print verbose output. Defaults to True.
    **kwargs
        Additional keyword arguments for specific file loaders:
        - key_name (str): variable name to read from a ``.mat`` file.
          Required for ``.mat``.
        - force_col_reading (bool): load ``.csv`` files even if they
          look row-oriented. Default is False.
        - record_idx (int): record to load from ``.adi*`` files.
          Default is 0.
        - channel_idxs (list[int]): channels to keep. Defaults to all
          channels.
        - resample_channels (dict[int, int]): channel index to target
          sampling rate, for ``.adi*`` files.
        - labels (list[str]): new channel names, one per column.
          Ignored if the length does not match.

    Returns
    -------
    np_data : NDArray[np.float64]
        Data with shape ``(n_channels, n_samples)``.
    data_df : pd.DataFrame
        Data with one column per channel.
    metadata : dict
        Metadata of the loaded data. Depending on the file type it can
        contain ``fs``, ``labels``, ``units`` and ``channel_idxs``, and
        always contains ``file_name``, ``file_dir`` and
        ``file_extension``.

    Raises
    ------
    TypeError
        If ``file_path`` is not a Path or str, or ``channel_idxs``
        contains invalid indices.
    UserWarning
        If the file extension is not supported (raised as an
        exception).
    """
    if not isinstance(file_path, PATH_LIKE):
        msg = "file_path should be a Path or a str."
        raise TypeError(msg)
    file_name = Path(file_path).name
    file_extension = file_name.split(".")[-1]
    file_ext = file_extension.lower()
    if verbose:
        logger.info("Detected .%s", file_ext)

    data_df, metadata = _load_by_extension(
        file_path, file_ext, file_extension, verbose, kwargs
    )
    metadata["file_name"] = file_name
    metadata["file_dir"] = Path(file_path).parent
    metadata["file_extension"] = file_extension

    data_df = _rename_channels(data_df, kwargs, verbose)
    if not file_ext.startswith("adi"):
        data_df = _select_channels(data_df, metadata, kwargs, verbose)

    np_data = np.flipud(np.rot90(data_df.to_numpy(), axes=(0, 1)))
    for item in ["fs", "labels", "units"]:
        if item not in metadata:
            logger.info("Metadata %s not found. Set it manually.", item)
    return np_data, data_df, metadata


def poly5unpad(to_be_read: PATH_LIKE) -> NDArray[np.float64]:
    """Convert a Poly5 read into an array without padding.

    This padding is a quirk in the python Poly5 interface that pads with
    zeros on the end.

    Parameters
    ----------
    to_be_read : Path or str
        Filename of python read Poly5

    Returns
    -------
    read_samples : NDArray[np.float64]
        Unpadded array

    """
    read_object = Poly5Reader(to_be_read)
    sample_number = read_object.num_samples
    return read_object.samples[:, :sample_number]


def matlab5_jkmn_to_array(file_name: PATH_LIKE) -> NDArray[np.float64]:
    """LEGACY FUNCTION.

    This file reads matlab5 files as produced in the Jonkman laboratory, on the
    Biopac system and returns arrays in the format and shape our the ReSurfEMG
    functions work on.

    Parameters
    ----------
    file_name : Path | str
        Filename of matlab5 files

    Returns
    -------
    read_samples : NDArray[np.float64]
        Arrayed data

    """
    file = sio.loadmat(str(file_name), mdict=None, appendmat=False)
    arrayed = np.rot90(file["data_emg"])
    output_copy = arrayed.copy()
    arrayed[4] = output_copy[0]
    arrayed[3] = output_copy[1]
    arrayed[1] = output_copy[3]
    arrayed[0] = output_copy[4]
    return arrayed


def csv_from_jkmn_to_array(file_name: PATH_LIKE) -> NDArray[np.float64]:
    """LEGACY FUNCTION.

    This file reads csv files as produced in the Jonkman laboratory, on the
    Biopac system and returns arrays in the format and shape our the ReSurfEMG
    functions work on.

    Parameters
    ----------
    file_name : Path | str
        Filename of csv files

    Returns
    -------
    arrayed : NDArray[np.float64]
        Arrayed data

    """
    file = pd.read_csv(file_name)
    new_df = (
        file.T.reset_index()
        .T.reset_index(drop=True)
        .set_axis([f"lead.{i + 1}" for i in range(file.shape[1])], axis=1)
    )
    arrayed = np.rot90(new_df)
    return np.flipud(arrayed)


def poly_dvrman(file_name: PATH_LIKE) -> NDArray[np.float64]:
    """LEGACY FUNCTION.

    This is a function to read in Duiverman type Poly5 files, which has 18
    layers/pseudo-leads, and return an array of the twelve  unprocessed leads
    for further pre-processing. The leads eliminated were RMS calculated on
    other leads (leads 6-12). The expected organization returned is from leads
    0-5 EMG data, then the following leads
    # 6 Paw: airway pressure (not always recorded)
    # 7 Pes: esophageal pressure (not always recorded)
    # 8 Pga: gastric pressure (not always recorded)
    # 9 RR: respiratory rate I guess (very unreliable)
    # 10 HR: heart rate
    # 11 Tach: number of breath (not reliable).

    Parameters
    ----------
    file_name : Path | str
        Filename of Poly5 Duiverman type file

    Returns
    -------
    data_samples : NDArray[np.float64]
        Arrayed data

    """
    data_samples = Poly5Reader(file_name)
    return np.vstack([data_samples.samples[:6], data_samples.samples[12:]])


def dvrmn_csv_to_array(file_name: PATH_LIKE) -> NDArray[np.float64]:
    """LEGACY FUNCTION.

    Transform an already preprocessed csv from the Duiverman lab into an EMG
    in the format our other functions can work on it. Note that some
    preprocessing steps are already applied so pipelines may need adjusting.

    Parameters
    ----------
    file_name : Path | str
        Filename of csv file

    Returns
    -------
    arrayed : NDArray[np.float64]
        Arrayed data

    """
    file = pd.read_csv(file_name)
    new_df = file.drop(["Events", "Time"], axis=1)
    arrayed = np.rot90(new_df)
    return np.flipud(arrayed)


def dvrmn_csv_freq_find(file_name: PATH_LIKE) -> int:
    """LEGACY FUNCTION.

    Extract the sampling rate of a Duiverman type csv of EMG. Note
    this data may be resampled down by a factor of 10.

    Parameters
    ----------
    file_name : Path | str
        Filename of csv file

    Returns
    -------
    sampling_frequency : int
        Detected sampling frequency

    """
    file = pd.read_csv(file_name)
    sample_points = len(file)
    time_string = file["Time"][sample_points - 1]
    seconds = float(time_string[5:10])
    minutes = float(time_string[2:4])
    hours = int(time_string[0:1])
    sum_time = (hours * 3600) + (minutes * 60) + seconds
    return round(sample_points / sum_time)


class BiopacMetadata(TypedDict):
    """Dictionary to store metadata from Biopac CSV files."""

    recording_date: str | None
    sample_time: float | None
    sample_time_unit: str | None
    channel_number: int
    labels: list[str]
    units: list[str]
    exp_name: str | None
    fs: int | None


def load_biopac_csv(
    file: str, amplifier_model: str = "EMG100C"
) -> tuple[pd.DataFrame, BiopacMetadata]:
    """Import data from a Biopac CSV file and return the data as a pandas DataFrame.

    Args:
        file (str): Path to the Biopac CSV file.
        amplifier_model (str): The model of the Biopac amplifier used for the recording.
            Default is "EMG100C". Used in the regex pattern to extract channel names,
            as BIOPAC's exporter automatically appends the amplifier's model
            to the channel names.

    Returns:
        tuple: A `(data_df, metadata)` pair. `data_df` is a pandas.DataFrame with a
            `Time [s]` column (sample timestamps in seconds) plus one column per
            channel, named by label. `metadata` is a dict with the keys:
            `recording_date`: Recording date and time.
            `sample_time`: Sample timestamp from the start of the recording, in seconds.
            `sample_time_unit`: Original unit of the sample time.
            `channel_number`: Number of channels in the recording.
            `labels`: Labels of the channels.
            `units`: Units of the channels.
            `exp_name`: Experiment name.
    """
    scalar_tokens = {
        "recording_date": re.compile(
            r"Recording on: (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3})"
        ),
        "sample_time": re.compile(r"([0-9]*\.[0-9]*) [m]?sec"),
        "sample_time_unit": re.compile(r"[0-9]*\.[0-9]* ([m]?sec)"),
        "channel_number": re.compile(r"([0-9]*) channels"),
    }

    channel_name_pattern = re.compile(
        r"^([A-Za-z0-9]+) - " + re.escape(amplifier_model) + r"$"
    )

    metadata: BiopacMetadata = {
        "recording_date": None,
        "sample_time": None,
        "sample_time_unit": None,
        "channel_number": -1,
        "labels": [],
        "units": [],
        "exp_name": None,
        "fs": None,
    }

    row_counter = 0
    with Path(file).open("r") as f:
        total_row_count = sum(1 for row in f)
        f.seek(0)
        _line = f.readline()
        row_counter += 1
        metadata["exp_name"] = _line.strip()
        while (not _line.startswith("sec")) and row_counter < total_row_count:
            _line = f.readline()
            row_counter += 1
            if not len(_line):
                continue
            for key, pattern in scalar_tokens.items():
                match = re.search(pattern, _line)
                if match is not None:
                    metadata[key] = match.group(1)
                    if (
                        key == "channel_number"
                        and metadata["channel_number"] is not None
                    ):
                        metadata["channel_number"] = int(metadata["channel_number"])
                        for _ in range(metadata["channel_number"]):
                            _line = f.readline()
                            row_counter += 1
                            match = re.search(channel_name_pattern, _line)
                            if match is not None:
                                metadata["labels"].append(match.group(1))
                                _line = f.readline().strip()
                                row_counter += 1
                                metadata["units"].append(_line)
                            if _line.startswith("sec"):
                                break
                    continue

    if metadata["sample_time"] is not None:
        scaling = 1e-3 if metadata["sample_time_unit"] == "msec" else 1.0
        metadata["sample_time"] = scaling * float(metadata["sample_time"])
        metadata["fs"] = int(1 / metadata["sample_time"])

    data_df = pd.read_csv(
        filepath_or_buffer=file,
        header=row_counter,
        names=["Time [s]", *metadata["labels"]],
        index_col=None,
        usecols=range(len(metadata["labels"]) + 1),
    )

    return data_df, metadata
