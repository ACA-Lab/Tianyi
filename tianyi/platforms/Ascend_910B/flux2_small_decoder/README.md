# FLUX.2 Small Decoder on Ascend 910B

[FLUX.2](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder) uses the full encoder and the small decoder in FP32. Place `input.png` in `outputs/`.

```bash
bash tianyi/platforms/Ascend_910B/flux2_small_decoder/run.sh --image /outputs/input.png --output /outputs/flux2_small_decoder.png
```

Measure RGB PSNR and SSIM on 42 [Wikimedia Commons football portraits](../../../../evaluation/commons_football_reconstruction/).

```bash
python3 -m evaluation.commons_football_reconstruction.evaluate_ascend910b --model flux2_small_decoder
```
