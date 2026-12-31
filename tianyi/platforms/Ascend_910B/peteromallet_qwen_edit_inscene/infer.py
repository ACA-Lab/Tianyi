from tianyi.models.qwen_edit_lora import EDIT, edit_rgb
from tianyi.platforms.Ascend_910B.qwen_edit import edit_noise, main


def edit(pipe, request, sampling):
    edit_rgb(
        pipe,
        request,
        sampling,
        prompt_prefix="Show a different image in the same scene of: ",
        size=(sampling["width"], sampling["height"]),
    )


if __name__ == "__main__":
    with edit_noise(original=True):
        main(
            "peteromallet_qwen_edit_inscene",
            edit,
            staged=True,
            eager_rms=True,
            base=EDIT,
        )
