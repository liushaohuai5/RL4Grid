"""Explicit physical contract shared by replay, runtime and publication."""

POWER_TOLERANCE_MW = 1e-7
ANGLE_TOLERANCE_RAD = 1e-7
INTEGER_TOLERANCE = 1e-6


def verification_policy():
    return dict(
        physical_row_tolerance_MW=POWER_TOLERANCE_MW,
        temporal_power_tolerance_MW=POWER_TOLERANCE_MW,
        angle_reference_tolerance_rad=ANGLE_TOLERANCE_RAD,
        integer_tolerance=INTEGER_TOLERANCE,
    )


def require_verification_policy(value):
    expected = verification_policy()
    if not isinstance(value, dict) or any(
        value.get(k) != v for k, v in expected.items()
    ):
        raise ValueError(
            "library requires explicit strict physical/temporal verification policy"
        )
