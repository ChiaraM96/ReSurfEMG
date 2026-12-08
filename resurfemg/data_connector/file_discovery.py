"""Find data files and folders by pattern and directory layout.

Copyright 2022 Netherlands eScience Center and University of Twente.
Licensed under the Apache License, version 2.0. See LICENSE for details.

Both functions return a DataFrame with one column per folder level, so
data organised as e.g. ``patient/date/file`` can be tabulated.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Iterable

logger = logging.getLogger(__name__)


def _resolve_data_pattern(file_name_regex: str | None, extension_regex: str | None) -> str:
    """Validate the name/extension patterns and build the glob pattern."""
    if file_name_regex is None:
        file_name_regex = "**"
    elif not isinstance(file_name_regex, str):
        msg = "file_name_regex should be a str."
        raise ValueError(msg)

    if extension_regex is None:
        extension_regex = "**"
    elif not isinstance(extension_regex, str):
        msg = "extension_regex should be a str."
        raise ValueError(msg)
    extension_regex = extension_regex.removeprefix(".")

    return f"**/{file_name_regex}.{extension_regex}"


def _resolve_folder_levels(
    folder_levels: list[str] | None,
) -> tuple[int | None, list[str]]:
    """Determine the matching depth and the DataFrame column names."""
    if isinstance(folder_levels, list):
        return len(folder_levels), [*folder_levels, "files"]
    if folder_levels is None:
        return None, ["files"]
    msg = "Provide either a list, or None as folder_levels."
    raise ValueError(msg)


def _classify_files(
    matching_files: Iterable[Path], base_path: Path, depth: int | None
) -> tuple[list[str | list[str]], list[list[str]]]:
    """Split matches into rows that fit the depth and those that don't."""
    matching: list[str | list[str]] = []
    non_matching: list[list[str]] = []
    for file in matching_files:
        rel = file.relative_to(base_path)
        parts = list(rel.parts)
        if depth is None:
            matching.append(str(rel))
        elif len(parts) == depth + 1:
            matching.append(parts)
        else:
            non_matching.append(parts)
    return matching, non_matching


def find_files(  # noqa: PLR0912
    base_path: str,
    file_name_regex: str | None = None,
    extension_regex: str | None = None,
    folder_levels: list[str] | str | None = None,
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
    base_path : str
        Directory to search.
    file_name_regex : str | None, optional
        Glob pattern for the file name without extension. Default is
        None, any name.
    extension_regex : str | None, optional
        Glob pattern for the extension, with or without a leading dot.
        Default is None, any extension. Files without an extension are
        never matched.
    folder_levels : list[str] | None, optional
        Names for the folder levels, e.g. ``["patient", "date"]``.
        Default is None, any depth.
    verbose : bool, optional
        If True, print the files left out because of their depth.
        Default is True.

    Returns
    -------
    pd.DataFrame
        One row per file. With ``folder_levels``, one column per level
        plus a ``files`` column with the file name; otherwise a single
        ``files`` column with the path relative to ``base_path``.

    Raises
    ------
    ValueError
        If ``base_path`` is not a directory, a pattern is not a string,
        or ``folder_levels`` is not a list or None.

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

    Find files by name at any depth (paths use the OS separator):

    >>> find_files("data", file_name_regex="rec1")
                           files
    0  p01/2024-01-10/rec1.poly5
    1  p02/2024-02-03/rec1.poly5

    Row order follows the file system and may differ.
    """
    root = Path(base_path)
    if not root.is_dir():
        msg = f"Specified base_path {base_path} cannot be found."
        raise ValueError(msg)

    data_pattern = _resolve_data_pattern(file_name_regex, extension_regex)
    depth, folder_levels = _resolve_folder_levels(folder_levels)

    matching_files = root.glob(data_pattern)
    matching_files_structure, non_matching_files_structure = _classify_files(matching_files, root, depth)

    files = pd.DataFrame(matching_files_structure, columns=folder_levels)
    if verbose and non_matching_files_structure:
        logger.info(
            "These files did not match the provided depth:\n%s",
            non_matching_files_structure,
        )
    return files


def find_folders(  # noqa: PLR0912
    base_path: str,
    folder_levels: list[str] | str | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Find subfolders at a given depth.

    If ``folder_levels`` is given, finds folders exactly that many
    levels below ``base_path``, with one column per level. Otherwise,
    finds only the immediate subfolders of ``base_path``.

    Parameters
    ----------
    base_path : str
        Directory to search.
    folder_levels : list[str] | None, optional
        Names for the folder levels, e.g. ``["patient", "date"]``.
        Default is None, which returns the immediate subfolders in a
        ``destination`` column.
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
    ValueError
        If ``base_path`` is not a directory, or ``folder_levels`` is not
        a list or None.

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
    root = Path(base_path)
    if not root.is_dir():
        msg = "Specified base_path cannot be found."
        raise ValueError(msg)

    if isinstance(folder_levels, list):
        depth = len(folder_levels)
    elif folder_levels is None:
        depth = None
        folder_levels = ["destination"]
    else:
        msg = "Provide either a list, or None as folder_levels."
        raise ValueError(msg)

    pattern = "*" if depth is None else "/".join(["*"] * depth)
    matching_dirs = [
        p
        for p in root.glob(pattern)
        if p.is_dir() and not any(part.startswith(".") for part in p.relative_to(root).parts)
    ]

    matching_path_structure = []
    non_matching_path_structure = []
    for path in matching_dirs:
        parts = list(path.relative_to(root).parts)
        if depth is None:
            matching_path_structure.append(parts[0])
        elif len(parts) >= depth:
            matching_path_structure.append(parts[:depth])
        else:
            non_matching_path_structure.append(parts)

    folders = pd.DataFrame(matching_path_structure, columns=folder_levels)
    if verbose and non_matching_path_structure:
        logger.info(
            "These paths did not match the provided depth:\n%s",
            non_matching_path_structure,
        )
    return folders


def filepaths_dict(paths: list) -> dict:
    """Convert a list of file paths into a nested dictionary structure."""
    max_depth = 2

    def _inner_iter(d: dict, paths: list) -> dict:
        if len(paths) == 1:
            d[paths[0]] = []
        elif len(paths) > max_depth:
            d[paths[0]] = _inner_iter(d.get(paths[0], {}), paths[1:])
        else:
            d.setdefault(paths[0], []).append(paths[1])  # was: d[paths[0]] = paths[1]
        return d

    path_dict = {}
    for path in paths:
        path_dict[path[0]] = _inner_iter(path_dict.get(path[0], {}), path[1:])

    return path_dict
