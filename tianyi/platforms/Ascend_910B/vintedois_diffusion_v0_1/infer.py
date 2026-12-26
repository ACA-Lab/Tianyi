from tianyi.models.stable_diffusion import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main


def load_vintedois(config, device):
    options = config["load_options"].copy()
    options.pop("feature_extractor")
    files = [*config["component_files"], "feature_extractor/preprocessor_config.json"]
    return load_pipeline(
        dict(config, component_files=files, load_options=options), device
    )


if __name__ == "__main__":
    main("vintedois_diffusion_v0_1", load_vintedois)
