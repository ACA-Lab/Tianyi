# FLUX.2 small decoder on MLU590

This checkpoint pairs the full FLUX.2 encoder with a smaller decoder. Reconstruction takes the posterior mode in FP32 and truncates the decoded values to 8-bit RGB. [Model weights](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/tree/a3efc24f613ef42d9428af62fdbd6f5fd8856c4a)

Example input · [input.png](../../../models/flux2_small_decoder/input.png)

```sh
bash tianyi/platforms/MLU_590/flux2_small_decoder/run.sh \
  --image /workspace/tianyi/models/flux2_small_decoder/input.png \
  --output /outputs/reconstructed.png
```

The evaluation downloads the 42 Wikimedia Commons reference crops and reports RGB PSNR and SSIM. [Evaluation protocol](../../../../evaluation/commons_football_reconstruction/README.md)

```sh
python3 evaluation/commons_football_reconstruction/evaluate_MLU590.py --model flux2_small_decoder
```
