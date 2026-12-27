"""equikey-lab: exact toy model of SE(3)-equivariant keypose guidance."""
from .core import (  # noqa: F401
    KEYPOSES, TOL2, cube_rotations, census, census_by_class,
    census_by_translation, symmetry_ambiguity, quantised_census,
    rotation_snap_sweep, translation_noise_sweep, scale_sweep,
    reflection_gap, augmentation_coverage, wall_census, accumulation,
)

__version__ = "0.1.0"
