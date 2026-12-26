from huggingface_hub import snapshot_download

from tianyi.models.qwen_image_edit_2511.infer import edit
from tianyi.models.qwen_quanto import load_pipeline as load_quanto_pipeline
from tianyi.platforms.Ascend_910B.quanto import materialize
from tianyi.platforms.Ascend_910B.qwen_edit import StagedEditPipeline, run_staged


def load_pipeline(config):
    base = snapshot_download(**config["base"])
    pipe = load_quanto_pipeline(base, StagedEditPipeline)
    materialize(pipe.text_encoder)
    materialize(pipe.transformer)
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()
    return pipe


if __name__ == "__main__":
    run_staged("firered_image_edit_1_1", load_pipeline, edit)
