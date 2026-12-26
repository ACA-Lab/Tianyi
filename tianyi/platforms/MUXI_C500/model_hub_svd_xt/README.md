# Model Hub SVD-XT on MUXI C500

[Stable Video Diffusion XT](https://huggingface.co/model-hub/stable-video-diffusion-img2vid-xt) animates a single image. The runner downloads the FP16 checkpoint from Hugging Face and passes the original RGB image to the pipeline. C500 uses the [A100 settings](../../../models/model_hub_svd_xt/config.json), including model CPU offload, a CPU random generator and two-frame decoding.

## Inference

Build the shared image from the repository root and set `MUXI_RENDER_DEVICE` to the allocated card's render node. The command writes 25 frames at 1024 × 576 and 7 fps to `outputs/model_hub_svd_xt/bear.mp4`.

Example input · [bear.jpg](../../../models/model_hub_svd_xt/bear.jpg)

```bash
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/model_hub_svd_xt/run.sh \
  --image /workspace/tianyi/models/model_hub_svd_xt/bear.jpg --seed 42 \
  --output /outputs/model_hub_svd_xt/bear.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads the 15 condition images and generates one video per image with seeds 42 through 56. Each clip uses 25 Euler steps, motion bucket 127 and noise augmentation 0.02. The captions are used only for scoring.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model model_hub_svd_xt
```
