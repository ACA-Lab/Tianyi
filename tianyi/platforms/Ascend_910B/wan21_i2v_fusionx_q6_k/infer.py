"""Generate a Wan2.1 I2V FusionX video from a reference image."""

from pathlib import Path

from PIL import Image

from tianyi.platforms.Ascend_910B.comfy_wan import image_to_video


def prepare_image(row, graph, models):
    import folder_paths

    # LoadImage decodes JPEG differently from the RGB PNG used in this workflow.
    path = Path(folder_paths.get_input_directory()) / graph["4"]["inputs"]["image"]
    with Image.open(row["image"]) as image:
        image.convert("RGB").save(path)


if __name__ == "__main__":
    image_to_video("wan21_i2v_fusionx_q6_k", condition=prepare_image)
