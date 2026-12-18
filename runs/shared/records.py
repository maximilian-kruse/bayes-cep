"""Helpers for the files that the runs of bayes-cep write.

Functions:
    describe_array: One-line summary of an array's name, shape, and value range.

Classes:
    ArrayRecord: Base class of a set of arrays that is stored as one `.npy` file per field.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Self

import numpy as np


def describe_array(name: str, array: np.ndarray) -> str:
    """One-line summary of an array: name, shape, value range and non-finite entries.

    Minimum, maximum and mean are taken over the finite entries only, so that a few `NaN`s do not
    hide the range of the rest; the counts of `NaN` and infinite entries are always reported.

    Args:
        name (str): Label for the array.
        array (np.ndarray): Numeric array.

    Returns:
        str: `"<name>: shape <shape>, min <min>, max <max>, mean <mean>, nan <count>, inf <count>"`;
            the statistics read `n/a` if there are no finite entries.
    """
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        statistics = "min n/a, max n/a, mean n/a"
    else:
        statistics = f"min {finite.min():.4g}, max {finite.max():.4g}, mean {finite.mean():.4g}"
    return (
        f"{name}: shape {array.shape}, {statistics}, "
        f"nan {np.isnan(array).sum()}, inf {np.isinf(array).sum()}"
    )


# ==================================================================================================
@dataclass(frozen=True)
class ArrayRecord:
    """A set of arrays (and scalars) stored as one `.npy` file per field.

    A subclass is a frozen dataclass that names the file of each of its fields in `FILE_NAMES`
    (field name to file name). Saving, loading and the list of files follow from that mapping, so
    there is no second place where the order or the names of the files could differ. A scalar
    field is stored as a 0-d array and read back as a Python scalar.

    Attributes:
        FILE_NAMES (Mapping[str, str]): File name of each field.
    """

    FILE_NAMES: ClassVar[Mapping[str, str]]

    @classmethod
    def describe_files(cls, descriptions: Mapping[str, str]) -> dict[str, str]:
        """File name to description, for the `outputs` of a run.

        Args:
            descriptions (Mapping[str, str]): Description of each field, by field name.

        Returns:
            dict[str, str]: The description of each file of the record.

        Raises:
            ValueError: If the descriptions do not cover exactly the fields of the record.
        """
        if set(descriptions) != set(cls.FILE_NAMES):
            raise ValueError(
                f"The descriptions are for {sorted(descriptions)}, but the fields of "
                f"{cls.__name__} are {sorted(cls.FILE_NAMES)}."
            )
        return {cls.FILE_NAMES[field]: text for field, text in descriptions.items()}

    @classmethod
    def file_paths(cls, directory: Path) -> list[Path]:
        """The files of the record in `directory`."""
        return [directory / file_name for file_name in cls.FILE_NAMES.values()]

    def save(self, directory: Path) -> None:
        """Write the fields into `directory`, which is created if missing."""
        directory.mkdir(parents=True, exist_ok=True)
        for field_name, file_name in self.FILE_NAMES.items():
            np.save(directory / file_name, getattr(self, field_name))

    @classmethod
    def load(cls, directory: Path) -> Self:
        """Read the fields from `directory`."""
        values = {}
        for field_name, file_name in cls.FILE_NAMES.items():
            array = np.load(directory / file_name)
            values[field_name] = array.item() if array.ndim == 0 else array
        return cls(**values)
