# VDO Animov 512x on MLU590

[VDO Animov 512x](https://huggingface.co/vdo/animov-512x/tree/b2b82ae626394cb326ad461d540a7dee4d116f6b) turns a prompt into a short video. The [A100 configuration](../../../models/vdo_animov_512x/config.json) produces eight 448 × 256 frames at 8 FPS. It uses 16 DDIM steps, guidance 7.5 and the negative prompt `blurry, deformed, static`.

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. The FP16 pipeline runs on one MLU. Initial noise uses the [shared A100 tables](../chronoedit_14b/README.md#inference). Prepare them once if they are missing from the Hugging Face cache.

```sh
bash tianyi/platforms/MLU_590/vdo_animov_512x/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/vdo_animov_512x/swimmer.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) generates 15 clips with seeds 42–56 and scores them on the CPU. The mean across 16 dimensions was **0.676622** on MLU590 and **0.675764** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model vdo_animov_512x
```
