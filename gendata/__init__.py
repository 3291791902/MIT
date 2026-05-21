"""Utilities for generating MIT inverse-training datasets."""

from .generator import (
    Bounds3D,
    ConductivityCase,
    DatasetConfig,
    FORWARD_FORMAT_NAME,
    IndexRange3D,
    LEGACY_TRAINING_FORMAT_NAME,
    MITForwardDataGenerator,
    SecondaryFieldConfig,
    SensorArray,
    SolveConfig,
)

__all__ = [
    "Bounds3D",
    "ConductivityCase",
    "DatasetConfig",
    "FORWARD_FORMAT_NAME",
    "IndexRange3D",
    "LEGACY_TRAINING_FORMAT_NAME",
    "MITForwardDataGenerator",
    "SecondaryFieldConfig",
    "SensorArray",
    "SolveConfig",
]
