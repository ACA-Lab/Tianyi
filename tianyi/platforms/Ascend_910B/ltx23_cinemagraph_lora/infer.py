from tianyi.platforms.Ascend_910B.comfy_ltx import main
from tianyi.platforms.Ascend_910B.ltx_video_combine import HANDLERS, save_silent_video

if __name__ == "__main__":
    main(
        "ltx23_cinemagraph_lora",
        image_node="167",
        prompt_node="352",
        prompt_key="value",
        seed_nodes=("115", "114"),
        copy_input=True,
        save_node="140",
        handlers=HANDLERS,
        encode=save_silent_video,
        output_field="images",
    )
