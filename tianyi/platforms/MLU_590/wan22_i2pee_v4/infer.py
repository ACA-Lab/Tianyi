"""Run the Wan 2.2 I2Pee V4 workflow on MLU590."""

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.wan22_i2pee_v4.infer import MODEL_DIR, encode_frames, load_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server

if __name__ == "__main__":
    run_image_workflow(
        MODEL_DIR,
        __doc__,
        load_workflow=load_workflow,
        image_node="304",
        prompt_node="301",
        seed_nodes=("400",),
        save_node="403",
        encode=encode_frames,
        prepare_adapter=prepare_native_server,
        server_module="tianyi.platforms.MLU_590.wan22_i2pee_v4.server",
    )
