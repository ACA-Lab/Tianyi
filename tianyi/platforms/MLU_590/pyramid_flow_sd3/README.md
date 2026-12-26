# Pyramid-Flow SD3 on MLU590

[Pyramid-Flow SD3](https://huggingface.co/rain1011/pyramid-flow-sd3/tree/a47c8ee2cbeda5813be9bc2bf67bc52ee6698ab3) generates a video across three spatial scales. The [384p preset](../../../models/pyramid_flow_sd3/config.json) uses 20 steps per scale for the first image and 10 for each subsequent video unit, with guidance 7 and 5 respectively. Each clip is 640 × 384 with 121 frames at 24 fps.

## Inference

Prepare the [shared A100 tables](../chronoedit_14b/README.md#inference) once for the initial noise. The first run downloads the checkpoint from Hugging Face. The transformer, text encoders and tiled VAE run in BF16 on one MLU590. The transformer processes 64 keys at a time and accumulates attention in FP32.

```sh
bash tianyi/platforms/MLU_590/pyramid_flow_sd3/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/pyramid_flow_sd3/sample.mp4
```

## Evaluation

The [VBench](../../../../evaluation/vbench_t2v/README.md) run generates 15 videos with seeds 42–56 and scores them on CPU. The mean across 16 dimensions was **0.718594** on MLU590 and **0.705534** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model pyramid_flow_sd3
```
