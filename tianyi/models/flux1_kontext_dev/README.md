# FLUX.1 Kontext Dev

FLUX.1 Kontext Dev edits images from text instructions. Inference uses the BF16 checkpoint, model CPU offload, 28 denoising steps and guidance scale 2.5. It resizes the RGB input to 512 × 512 and lets the pipeline choose the output dimensions. The launcher downloads the pinned model from ModelScope. [Model and license](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev/tree/5c690de7673c75afa6fa81d0f5f198216f088d33) · [Weights](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/tree/5c690de7673c75afa6fa81d0f5f198216f088d33)

## Inference

Example input · [castle.jpg](castle.jpg)

```bash
bash tianyi/models/flux1_kontext_dev/run.sh --image /workspace/tianyi/models/flux1_kontext_dev/castle.jpg \
    --prompt 'Add a small wooden chair' --output /outputs/edited.png
```

## Evaluation

[ImgEdit](../../../evaluation/imgedit/README.md) skips cases 433, 1020 and 1026
before generation. Each of the remaining 47 images keeps its original seed.

```sh
python3 evaluation/imgedit/evaluate.py --model flux1_kontext_dev
```

The judge writes the 47-image mean and normalized score to
`outputs/flux1_kontext_dev/imgedit47/metrics.json`.
