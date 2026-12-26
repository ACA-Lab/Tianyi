# Nunchaku FLUX.1 Fill

M001390 uses the rank-32 INT4 transformer on one A100 with BF16 text encoders and VAE. Sampling used 50 steps and guidance 30. The Fill run made the whole source editable with a full-white mask and generated 1024 × 1024 outputs. Use a Hugging Face account with access to the FLUX.1 Fill base. [Transformer](https://huggingface.co/nunchaku-ai/nunchaku-flux.1-fill-dev/tree/bd9090363fdf5ad9fee222e8d9ef5f0dd8060682) · [Base components](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev/tree/358293da0354175698b67ec8299acf928313a78a)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/nunchaku_flux_fill/run.sh \
  --image /workspace/tianyi/models/nunchaku_flux_fill/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate.py --model nunchaku_flux_fill
```

The archived ImgEdit-Bench run scored all 50 instructions with CUDA seeds 42–91. Its judge mean was **2.35/5 = 0.47**, including 11 responses with a score-order violation. [Evaluation protocol](../../../evaluation/imgedit/README.md)
