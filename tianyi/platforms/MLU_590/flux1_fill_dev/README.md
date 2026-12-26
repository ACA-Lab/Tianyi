# FLUX.1 Fill Dev on MLU590

FLUX.1 Fill edits the masked part of a photo. ImgEdit provides a source image and a text instruction, so the runner creates a white mask over the entire photo.

## Inference

Example input · [castle.jpg](../../../models/flux1_fill_dev/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/flux1_fill_dev/run.sh \
  --image /workspace/tianyi/models/flux1_fill_dev/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/fill.png
```

The first run downloads the [checkpoint and pipeline files](https://modelscope.cn/models/AI-ModelScope/FLUX.1-Fill-dev) from ModelScope. The MLU runs the BF16 pipeline. Idle components move back to host memory between stages.

## ImgEdit

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model flux1_fill_dev
```

The [A100 settings](../../../models/flux1_fill_dev/config.json) specify 50 steps, guidance 30 and a 1232 × 1632 output. Both platforms generate the initial noise on CPU using seeds 42–91. The [ImgEdit Judge](../../../../evaluation/imgedit/README.md) scored the 50 edits at **0.512** on MLU590 and **0.496** on A100.

Results go to `outputs/flux1_fill_dev/imgedit50-mlu590/metrics.json`.
