from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.Ascend_910B.comfy_wan import generate, save_video

if __name__ == "__main__":
    generate(
        "wan21_t2v_fusionx_q6_k",
        read_requests("Generate a video with Wan2.1 T2V FusionX Q6_K."),
        save=save_video,
        prompt="5",
        negative="6",
        shift="8",
        sampler="9",
        output="11",
        npu_solver=True,
    )
