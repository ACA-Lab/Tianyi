# Nunchaku FLUX.1 Kontext

M001391 uses the rank-32 INT4 transformer on one A100 with BF16 text encoders and VAE. Sampling used 28 steps and guidance 2.5. The Kontext pipeline chose its output dimensions from the source image. Its ModelScope base shares the pinned files used by Tianyi’s other Kontext models. [Transformer](https://huggingface.co/nunchaku-ai/nunchaku-flux.1-kontext-dev/tree/70dff7728491f3016e256137e8f7d87812af0b4f) · [Base components](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/nunchaku_flux_kontext/run.sh \
  --image /workspace/tianyi/models/nunchaku_flux_kontext/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate.py --model nunchaku_flux_kontext
```

The archived ImgEdit-Bench run scored all 50 instructions with CUDA seeds 42–91. Its judge mean was **3.57/5 = 0.714**, including 17 responses with a score-order violation. [Evaluation protocol](../../../evaluation/imgedit/README.md)
