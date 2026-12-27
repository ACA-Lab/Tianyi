from evaluation.zenctrl_gso30.evaluate import main
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    main(
        inference_module="tianyi.platforms.Ascend_910B.zenctrl.infer",
        gallery_device="npu:0",
    )
