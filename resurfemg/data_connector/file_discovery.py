"""Find data files and folders by pattern and directory layout.

Copyright 2022 Netherlands eScience Center and University of Twente.
Licensed under the Apache License, version 2.0. See LICENSE for details.

Both functions return a DataFrame with one column per folder level, so
data organised as e.g. ``patient/date/file`` can be tabulated.
"""

import warnings
from pathlib import Path, PurePath

import pandas as pd

DEFAULT_PATTERN = "*"


def _check_valid_path(path: str | Path) -> bool:
    """Check if the provided path is valid."""
    if not isinstance(path, (str, Path)):
        msg = "base_path should be a str or Path."
        raise TypeError(msg)
    if not Path(path).is_dir():
        msg = "Specified path cannot be found."
        raise ValueError(msg)
    return True


def _check_folder_levels(
    folder_levels: list[str] | str | None,
) -> tuple[list[str], int]:
    if folder_levels is None:
        folder_levels = ""
    if not isinstance(folder_levels, (list, str)):
        msg = "folder_levels should be a list or str."
        raise TypeError(msg)
    if isinstance(folder_levels, str):
        folder_levels = [folder_levels] if folder_levels else []
    return list(folder_levels), len(folder_levels)


def find_files(
    base_path: str | Path,
    file_name_pattern: str = DEFAULT_PATTERN,
    extension_pattern: str | None = None,
    folder_levels: list[str] | str | None = "",
    verbose: bool = True,
    **kwargs,
) -> pd.DataFrame:
    """Find files by name pattern and folder depth.

    Searches ``base_path`` recursively for files matching
    ``<file_name_pattern>.<extension_pattern>``. Note: The patterns use glob
    syntax (``*``, ``?``, ``[abc]``), not regular expressions.

    If ``folder_levels`` is given, only files exactly that many folders
    below ``base_path`` are kept, and each folder level gets its own
    column. Files at other depths are left out, and listed if
    ``verbose`` is True.

    Parameters
    ----------
    base_path : str | Path
        Directory to search.
    file_name_pattern : str, optional
        Glob pattern for the file name without extension. Default is
        ``"*"``, any name.
    extension_pattern : str | None, optional
        Glob pattern for the extension, without the leading dot.
        Default is None, which matches files with any or no
        extension. An empty string matches files with no extension.
    folder_levels : list[str] | str | None, optional
        Names for the folder levels, e.g. ``["patient", "date"]``. A
        single string names one level. Default is ``""``, any depth;
        None or an empty list behave the same.
    verbose : bool, optional
        If True, print the files left out because of their depth.
        Default is True.
    kwargs
        Deprecated keyword arguments: ``file_name_regex`` and
        ``extension_regex``.

    Returns
    -------
    pd.DataFrame
        One row per file. With ``folder_levels``, one column per level
        plus a ``files`` column with the file name; otherwise a single
        ``files`` column with the POSIX-style path relative to
        ``base_path``.

    Raises
    ------
    TypeError
        If ``base_path`` is not a str or Path, a pattern is not a
        string, or ``folder_levels`` is not a list, str or None.
    ValueError
        If ``base_path`` is not a directory.

    Examples
    --------
    Given this layout::

        data/
            p01/2024-01-10/rec1.poly5
            p01/2024-01-12/rec2.poly5
            p02/2024-02-03/rec1.poly5
            p02/2024-02-03/notes.txt

    Tabulate all ``.poly5`` files by patient and date:

    >>> find_files(
    ...     "data", extension_pattern="poly5",
    ...     folder_levels=["patient", "date"]
    ... )
      patient        date       files
    0     p01  2024-01-10  rec1.poly5
    1     p01  2024-01-12  rec2.poly5
    2     p02  2024-02-03  rec1.poly5

    Find files by name at any depth:

    >>> find_files("data", file_name_pattern="rec1")
                           files
    0  p01/2024-01-10/rec1.poly5
    1  p02/2024-02-03/rec1.poly5

    Row order follows the file system and may differ.
    """
    for old, new in (
        ("file_name_regex", "file_name_pattern"),
        ("extension_regex", "extension_pattern"),
    ):
        if old in kwargs:
            warnings.warn(
                f"'{old}' is deprecated; use '{new}' (glob syntax).",
                FutureWarning,
                stacklevel=2,
            )
    file_name_pattern = kwargs.pop("file_name_regex", file_name_pattern)
    extension_pattern = kwargs.pop("extension_regex", extension_pattern)

    if kwargs:
        msg = f"Unexpected keyword arguments: {', '.join(kwargs)}"
        raise TypeError(msg)
    _check_valid_path(base_path)

    if not isinstance(file_name_pattern, str):
        msg = "file_name_pattern should be a str."
        raise TypeError(msg)

    if extension_pattern is not None and not isinstance(
        extension_pattern, str
    ):
        msg = "extension_pattern should be a str or None."
        raise TypeError(msg)

    folder_levels, depth = _check_folder_levels(folder_levels)
    columns = [*folder_levels, "files"]

    glob_pattern = (
        file_name_pattern
        if not extension_pattern  # None or ""
        else f"{file_name_pattern}.{extension_pattern}"
    )
    matching_files = (
        path for path in Path(base_path).rglob(glob_pattern) if path.is_file()
    )
    if extension_pattern == "":
        matching_files = (p for p in matching_files if not p.suffix)

    files_structure = [
        file_name.relative_to(base_path).parts for file_name in matching_files
    ]

    matching_files_structure = []
    non_matching_files_structure = []
    for file in files_structure:
        file_depth = len(file)
        if depth == 0:
            matching_files_structure.append((PurePath(*file).as_posix(),))
        elif file_depth - 1 == depth:
            matching_files_structure.append(file)
        else:
            non_matching_files_structure.append(file)

    files = pd.DataFrame(matching_files_structure, columns=pd.Index(columns))
    if verbose is True and len(non_matching_files_structure) > 0:
        print(
            "These files did not match the provided depth:\n",
            (non_matching_files_structure),
        )
    return files


def find_folders(
    base_path: str | Path,
    folder_levels: list[str] | str | None = "",
    verbose: bool = True,
) -> pd.DataFrame:
    """Find subfolders at a given depth.

    If ``folder_levels`` is given, finds folders exactly that many
    levels below ``base_path``, with one column per level. Otherwise,
    finds only the immediate subfolders of ``base_path``.

    Parameters
    ----------
    base_path : str | Path
        Directory to search.
    folder_levels : list[str] | str | None, optional
        Names for the folder levels, e.g. ``["patient", "date"]``. A
        single string names one level. Default is ``""``, which returns
        the immediate subfolders in a ``destination`` column; None or an
        empty list behave the same.
    verbose : bool, optional
        If True, print paths that don't match the depth. Default is
        True.

    Returns
    -------
    pd.DataFrame
        One row per folder, with one column per level, or a single
        ``destination`` column.

    Raises
    ------
    TypeError
        If ``base_path`` is not a str or Path, or ``folder_levels`` is
        not a list, str or None.
    ValueError
        If ``base_path`` is not a directory.

    Examples
    --------
    Given this layout::

        data/
            p01/2024-01-10/
            p01/2024-01-12/
            p02/2024-02-03/

    List the recording sessions per patient:

    >>> find_folders("data", folder_levels=["patient", "date"])
      patient        date
    0     p01  2024-01-10
    1     p01  2024-01-12
    2     p02  2024-02-03

    List the immediate subfolders:

    >>> find_folders("data")
      destination
    0         p01
    1         p02

    Row order follows the file system and may differ.
    """
    _check_valid_path(base_path)

    folder_levels, depth = _check_folder_levels(folder_levels)
    if depth == 0:
        folder_levels = ["destination"]

    matching_paths = Path(base_path).glob("*/" * max(depth, 1))
    path_structure = [
        path_name.relative_to(base_path).parts for path_name in matching_paths
    ]

    matching_path_structure = []
    non_matching_path_structure = []
    for sub_path in path_structure:
        subpath_depth = len(sub_path)
        if subpath_depth == max(depth, 1):
            matching_path_structure.append(sub_path)
        else:
            non_matching_path_structure.append(sub_path)

    folders = pd.DataFrame(
        matching_path_structure, columns=pd.Index(folder_levels)
    )
    if verbose is True and len(non_matching_path_structure) > 0:
        print(
            "These paths did not match the provided depth:\n",
            (non_matching_path_structure),
        )
    return folders
