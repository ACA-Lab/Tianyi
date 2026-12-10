"""Frozen shape and sample count for the external LIDC-IDRI evaluation."""

VOLUME_SHAPE = (216, 176, 200)
COUNT = 100

GENERATION_ARGS = (
    "--finding",
    "Cardiomegaly",
    "--finding",
    "Pleural effusion",
    "--sex",
    "M",
    "--age",
    "60-69",
    "--kernel",
    "Br40f",
    "--steps",
    "50",
    "--seed",
    "42",
    "--count",
    str(COUNT),
    "--output-dir",
    "/outputs/generated",
)
