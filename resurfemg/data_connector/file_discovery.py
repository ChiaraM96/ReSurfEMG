"""Find data files and folders by pattern and directory layout.

Copyright 2022 Netherlands eScience Center and University of Twente.
Licensed under the Apache License, version 2.0. See LICENSE for details.

Both functions return a DataFrame with one column per folder level, so
data organised as e.g. ``patient/date/file`` can be tabulated.
"""

from pathlib import Path, PurePath

import pandas as pd

DEFAULT_REGEX = "*"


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
    file_name_regex: str = DEFAULT_REGEX,
    extension_regex: str = DEFAULT_REGEX,
    folder_levels: list[str] | str | None = "",
    verbose: bool = True,
) -> pd.DataFrame:
    """Find files by name pattern and folder depth.

    Searches ``base_path`` recursively for files matching
    ``<file_name_regex>.<extension_regex>``. Despite the parameter
    names, the patterns use glob syntax (``*``, ``?``, ``[abc]``), not
    regular expressions.

    If ``folder_levels`` is given, only files exactly that many folders
    below ``base_path`` are kept, and each folder level gets its own
    column. Files at other depths are left out, and listed if
    ``verbose`` is True.

    Parameters
    ----------
    base_path : str | Path
        Directory to search.
    file_name_regex : str, optional
        Glob pattern for the file name without extension. Default is
        ``"*"``, any name.
    extension_regex : str, optional
        Glob pattern for the extension, without the leading dot.
        Default is ``"*"``, any extension. Files without an extension
        are never matched.
    folder_levels : list[str] | str | None, optional
        Names for the folder levels, e.g. ``["patient", "date"]``. A
        single string names one level. Default is ``""``, any depth;
        None or an empty list behave the same.
    verbose : bool, optional
        If True, print the files left out because of their depth.
        Default is True.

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
    ...     "data", extension_regex="poly5", folder_levels=["patient", "date"]
    ... )
      patient        date       files
    0     p01  2024-01-10  rec1.poly5
    1     p01  2024-01-12  rec2.poly5
    2     p02  2024-02-03  rec1.poly5

    Find files by name at any depth:

    >>> find_files("data", file_name_regex="rec1")
                           files
    0  p01/2024-01-10/rec1.poly5
    1  p02/2024-02-03/rec1.poly5

    Row order follows the file system and may differ.
    """
    _check_valid_path(base_path)

    if not isinstance(file_name_regex, str):
        msg = "file_name_regex should be a str."
        raise TypeError(msg)

    if not isinstance(extension_regex, str):
        msg = "extension_regex should be a str."
        raise TypeError(msg)

    folder_levels, depth = _check_folder_levels(folder_levels)
    folder_levels = [*folder_levels, "files"]

    matching_files = Path(base_path).rglob(
        file_name_regex + "." + extension_regex
    )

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

    files = pd.DataFrame(
        matching_files_structure, columns=pd.Index(folder_levels)
    )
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
    path_structure = []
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
