# Nunchaku FLUX.1 Fill on MLU590

M001390 runs Nunchaku's rank-32 INT4 FLUX.1 Fill transformer with BF16 text encoders and VAE. The adapter uses a full-white mask for instruction editing and generates a 1024 × 1024 image in 50 steps with guidance 30.

The launcher downloads the [INT4 transformer](https://huggingface.co/nunchaku-ai/nunchaku-flux.1-fill-dev/tree/bd9090363fdf5ad9fee222e8d9ef5f0dd8060682) and the [FLUX.1 Fill base components](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev/tree/358293da0354175698b67ec8299acf928313a78a). The base requires a Hugging Face account with access.

Example input · [castle.jpg](../../../models/nunchaku_flux_fill/castle.jpg)

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs" tianyi/platforms/MLU_590/nunchaku_flux_fill/run.sh \
  --image /workspace/tianyi/models/nunchaku_flux_fill/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --output /outputs/edit.png
```

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model nunchaku_flux_fill
```

The evaluation downloads ImgEdit-Bench, runs 50 instructions with seeds 42–91, and writes the Judge results to `outputs/nunchaku_flux_fill/imgedit50-mlu590/`.
