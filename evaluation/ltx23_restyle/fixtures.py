"""The archived source and style pairs in evaluation order."""

import json
from pathlib import Path


def read_fixtures():
    return json.loads(Path(__file__).with_name("fixtures.json").read_text())


def prompt_for(row):
    return (
        f"Make it {row['style']} style. Preserve the source video subject, scene, action, "
        "identities, framing and motion; apply the reference image's visual style consistently."
    )
