"""Run the two-stage LTX-2 Dolly Left workflow on Ascend 910B."""

from tianyi.platforms.Ascend_910B.comfy_ltx import main


def select_sampler(sampler_name):
    from comfy.samplers import KSAMPLER
    from RES4LYF.beta.rk_sampler_beta import sample_rk_beta

    return (KSAMPLER(sample_rk_beta, {"rk_type": sampler_name}),)


if __name__ == "__main__":
    main(
        "ltx2_camera_dolly_left",
        prompt_node="6",
        seed_nodes=("13", "22"),
        save_node="31",
        handlers={"KSamplerSelect": select_sampler},
        native_noise=True,
    )
