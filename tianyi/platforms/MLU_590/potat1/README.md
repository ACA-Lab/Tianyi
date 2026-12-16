# Potat1 on MLU590

[Potat1](https://huggingface.co/camenduru/potat1/tree/0025067347b65c89c56353259c41912b5de6fe7e) turns a text prompt into a short video. The [A100 settings](../../../models/potat1/config.json) use the checkpoint's DDIM scheduler, 30 steps and guidance 8. Each clip has 12 frames at 576 × 320 and plays at 4 FPS.

## Inference

Run from the repository root with the shared MLU590 image and [cached A100 tables](../chronoedit_14b/README.md#inference). The first run downloads the FP16 checkpoint from Hugging Face. One MLU generates the frames. Both platforms round pixel values to the nearest integer before H.264 encoding.

```sh
bash tianyi/platforms/MLU_590/potat1/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/potat1/swimmer.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) generates 15 clips with seeds 42–56 and scores them on the CPU. The mean across 16 dimensions was **0.734133** on MLU590 and **0.735506** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model potat1
```
