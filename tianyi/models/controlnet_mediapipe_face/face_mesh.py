"""Render the MediaPipe face mesh used for ControlNet conditioning."""

from PIL import Image


def render_face(detector, image):
    mesh = detector(
        image,
        detect_resolution=512,
        image_resolution=512,
        max_faces=1,
        min_confidence=0.5,
    )
    return mesh.convert("RGB").resize((512, 512), Image.Resampling.NEAREST)
