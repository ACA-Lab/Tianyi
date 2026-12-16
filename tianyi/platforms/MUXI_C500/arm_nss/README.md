# Arm Neural Super Sampling on MetaX C500

[Arm NSS](https://huggingface.co/Arm/neural-super-sampling) reconstructs frames at twice the input resolution using color, depth, motion and camera data. The C500 launcher uses the [same configuration as A100](../../../models/arm_nss/config.json), with the high-quality NSS v1 checkpoint and the PyTorch backend in FP32.

## Inference

Build the shared image from the repository root and select your card's render node. Download the [official test sequence](https://huggingface.co/datasets/Arm/neural-graphics-dataset/tree/927bc07a1ad28f2a59c3d957d6b2f9e0f036fadb/nss/test) into `outputs/nss/test`. The launcher downloads the checkpoint on first use.

~~~sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/arm_nss/run.sh --test-dir /outputs/nss/test
~~~

The model processes the frames in order and saves PNGs in `outputs/predicted`.

## Evaluation

The [NSS benchmark](../../../../evaluation/arm_nss/README.md) downloads the test sequence automatically. It measures PSNR, SSIM and temporal PSNR on the model outputs before PNG conversion.

~~~sh
python3 -m evaluation.arm_nss.evaluate_MUXIC500
~~~
