from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    evaluate(
        "commons_portraits",
        [
            "clearreality_v1",
            "diffbir_v1_general",
            "jasper_flux_upscaler",
            "ultrasharp",
            "ultrasharp_v2",
            "qai_realesrgan_general_x4v3",
        ],
        "commons-portraits",
        python_paths={
            "diffbir_v1_general": "/opt/tianyi/diffbir-v1:/opt/lightning19",
            "jasper_flux_upscaler": "/opt/flux:/opt/sd1:/opt/wan",
        },
    )
