# FLUX.1 Kontext Dev

The A100 run used the BF16 checkpoint, model CPU offload, 28 denoising steps and guidance scale 2.5. It resized the RGB input to 512 × 512 and let the pipeline choose the output dimensions. The launcher downloads the pinned model from ModelScope. [Model and license](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev/tree/5c690de7673c75afa6fa81d0f5f198216f088d33) · [Weights](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/tree/5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [castle.jpg](castle.jpg)

```bash
bash tianyi/models/flux1_kontext_dev/run.sh --image /workspace/tianyi/models/flux1_kontext_dev/castle.jpg \
    --prompt 'Add a small wooden chair' --output /outputs/edited.png
python3 evaluation/imgedit/evaluate.py --model flux1_kontext_dev
```

The primary score is **3.41/5 (0.682)** from the archived 47-image subset `M000225-edit47-03`, which excluded cases 433, 1020 and 1026. The command above scores all 50 images once and writes the 47-image result under `primary_subset` in `metrics.json`. The archived full run `M000225-edit-27` scored **3.49/5 (0.698)**. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
