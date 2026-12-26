# FLUX.2 small decoder on MetaX C500

This checkpoint pairs the full FLUX.2 encoder with its small decoder. Both platforms reconstruct RGB images in FP32 using the encoder's posterior mode. The first run downloads the pinned Diffusers checkpoint. [Checkpoint](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/tree/a3efc24f613ef42d9428af62fdbd6f5fd8856c4a)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [input.png](../../../models/flux2_small_decoder/input.png)

```sh
bash tianyi/platforms/MUXI_C500/flux2_small_decoder/run.sh \
  --image /workspace/tianyi/models/flux2_small_decoder/input.png \
  --output /outputs/reconstructed.png
```

## Evaluation

```sh
python3 -m evaluation.commons_football_reconstruction.evaluate_MUXIC500 --model flux2_small_decoder
```

For the same 42 Wikimedia Commons crops, C500 scored **33.519038 dB PSNR** and **0.911332 SSIM**. A100 scored **33.518531 dB PSNR** and **0.911307 SSIM**. [Dataset and scoring](../../../../evaluation/commons_football_reconstruction/README.md)
