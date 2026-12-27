# Arm Neural Super Sampling evaluation

[Arm Model Gym](https://github.com/arm/neural-graphics-model-gym/tree/cd738f23af990c53260e2b3aeb104bc091541e96) evaluates the 100 frames of the [official NSS test sequence](https://huggingface.co/datasets/Arm/neural-graphics-dataset) in order. The model keeps its temporal state across frames. The evaluator measures PSNR and SSIM on unquantized predictions and computes streaming temporal PSNR from differences between consecutive frames.

The scene is Amazon Lumberyard Bistro from Morgan McGuire's Computer Graphics Archive, licensed under CC BY 4.0.

## A100

Follow the [A100 setup](../../tianyi/models/arm_nss/README.md) and run from the repository root.

~~~sh
python3 evaluation/arm_nss/evaluate.py
~~~

## Ascend 910B

Run the [FP32 model](../../tianyi/platforms/Ascend_910B/arm_nss/) on one card.

~~~sh
python3 evaluation/arm_nss/evaluate_ascend910b.py
~~~

## MetaX C500

Build the [shared C500 image](../../tianyi/platforms/MUXI_C500/arm_nss/README.md) and set `MUXI_RENDER_DEVICE` to your card's render node. The evaluator fetches the checkpoint and test data on first use.

~~~sh
python3 -m evaluation.arm_nss.evaluate_MUXIC500
~~~

The C500 run writes predictions and `metrics.json` to `outputs/arm_nss/test-muxic500`. Entry `99` of each metric gives its cumulative value for the full sequence.

| Platform | PSNR (dB) | SSIM | Streaming tPSNR (dB) |
| --- | ---: | ---: | ---: |
| A100 | 26.35283 | 0.894354 | 24.43194 |
| MetaX C500 | 26.35056 | 0.894288 | 24.42994 |
| Ascend 910B | 26.35264 | 0.894356 | 24.43192 |
