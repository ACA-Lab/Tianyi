# TryOffAnyone

[Tiled garment extraction](https://github.com/ixarchakos/try-off-anyone) from a dressed person and a clothing mask. The A100 CUDA 12.4 image supplies the author pipeline. The launcher downloads the checkpoints from Hugging Face.

```bash
scripts/run_a100.sh a100-cu124-tryoffanyone --build-only
GPU_ID=0 tianyi/models/tryoffanyone/run.sh \
    --image inputs/person.jpg --mask inputs/mask.jpg --output /outputs/garment.png
```

## Evaluation

```bash
GPU_ID=0 python3 -m evaluation.tryoffanyone.evaluate --model tryoffanyone
```

The evaluation uses 50 person images and paired garments from VITON-HD, with the author's masks from Hugging Face. ImgEdit Judge sees the person, mask, paired garment, and generated garment in that order. The archived score is 0.748 (3.74/5), with 9 Judge score-order violations recorded.
