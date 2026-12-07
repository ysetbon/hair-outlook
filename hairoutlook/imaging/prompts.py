"""Turn the numeric estimate into an edit instruction an image model can follow."""
from __future__ import annotations


def describe_density(change_pct: float) -> str:
    if change_pct < 3:
        return "no visible change in hair density"
    if change_pct < 12:
        return "a subtle increase in hair density"
    if change_pct < 25:
        return "a moderate, clearly visible increase in hair density"
    return "a marked increase in hair density"


def build_prompt(change_pct: float, scalp_before: float, scalp_target: float,
                 zone: str = "the masked thinning area") -> str:
    return (
        "Edit this clinical scalp photo of the same person. Keep everything identical: "
        "face, skin tone, lighting, camera angle, background, haircut length, hair colour and texture. "
        f"Change only {zone}: {describe_density(change_pct)}. "
        f"Scalp should be visible in about {scalp_target:.0%} of that area instead of {scalp_before:.0%}; "
        "existing strands slightly thicker. "
        "Natural, unstyled, clinical photograph. Do not create a new hairline, do not fill areas "
        "that are fully bald, no retouching, no change outside the area."
    )


REFERENCE_NOTE = (
    "Reference images 2+ show real month-6 results of similar patients; match their realism, "
    "not their identity."
)
