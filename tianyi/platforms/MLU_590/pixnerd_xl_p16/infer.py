"""Generate ImageNet-class images with PixNerd XL P16 on MLU590."""

from tianyi.models.pixnerd_xl_p16.infer import main


def configure_prediction(prediction):
    trainer = prediction["trainer"]
    trainer["accelerator"] = "mlu"
    trainer["precision"] = None
    trainer["strategy"] = {
        "class_path": "lightning.pytorch.strategies.SingleDeviceStrategy",
        "init_args": {"device": "mlu:0"},
    }
    trainer["plugins"] = [
        {
            "class_path": "lightning.pytorch.plugins.MixedPrecision",
            "init_args": {"precision": "bf16-mixed", "device": "mlu"},
        }
    ]


if __name__ == "__main__":
    main(configure_prediction)
