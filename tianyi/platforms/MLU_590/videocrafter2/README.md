# VideoCrafter2 on MLU590

[VideoCrafter2](https://github.com/AILab-CVC/VideoCrafter/tree/f6c7f7f28f71d3069a9ee0e002d2f4b019eb78f6) generates a 16-frame clip from a text prompt. The first run downloads the [512 × 320 checkpoint](https://huggingface.co/VideoCrafter/VideoCrafter2/tree/7b4079838622fcba3fc2c9575210df3ed1cb8d69) from Hugging Face.

## Inference

Run from the repository root with the shared MLU590 image and [cached A100 tables](../chronoedit_14b/README.md#inference). The FP32 model runs on one MLU. The sampler uses the tables for the initial noise and each of the 50 DDIM steps.

The [A100 settings](../../../models/videocrafter2/config.json) use guidance 12 and eta 1. The model receives 28 as its frame rate conditioning value. The MP4 plays at 10 FPS.

```sh
bash tianyi/platforms/MLU_590/videocrafter2/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/videocrafter2/swimmer.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) generates 15 clips with seeds 42–56 and scores them on the CPU. The mean across 16 dimensions was **0.692749** on MLU590 and **0.692638** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model videocrafter2
```
