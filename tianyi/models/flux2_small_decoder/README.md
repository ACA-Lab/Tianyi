# FLUX.2 small decoder

The Diffusers checkpoint contains both the full FLUX.2 encoder and the small decoder. This reconstruction path uses the posterior mode in float32 and clips the decoded RGB values before conversion to 8-bit pixels. [Diffusers checkpoint](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/tree/a3efc24f613ef42d9428af62fdbd6f5fd8856c4a)

Example input · [input.png](input.png)

```sh
bash tianyi/models/flux2_small_decoder/run.sh --image /workspace/tianyi/models/flux2_small_decoder/input.png --output /outputs/reconstructed.png
python3 evaluation/commons_football_reconstruction/evaluate.py --model flux2_small_decoder
```

Run `M000245-commons2026-reconstruction-20261107` scored **33.518531 dB mean PSNR** and **0.911307 mean SSIM** for 42 portrait crops on one A100, using Diffusers 0.39.0. [Evaluation](../../../evaluation/commons_football_reconstruction/README.md)
