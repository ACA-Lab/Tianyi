# CogVideoX1.5-5B on MLU590

[CogVideoX1.5-5B](https://huggingface.co/zai-org/CogVideoX1.5-5B/tree/fdc5267c90b5c06492985b966e43aae984e189e0) generates 81 frames at 1360 × 768 from a text prompt. The [A100 configuration](../../../models/zai_cogvideox_15_5b/config.json) uses BF16, 50 DDIM steps, guidance 6 and 8 fps. Both platforms use VAE tiling and slicing.

## Inference

Prepare the [shared A100 tables](../chronoedit_14b/README.md#inference) once for the initial noise. The first run downloads the weights from Hugging Face. A100 uses sequential CPU offload. The 80 GB MLU590 keeps the model on the card and computes rotary position tables on the CPU.

```sh
bash tianyi/platforms/MLU_590/zai_cogvideox_15_5b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/zai_cogvideox_15_5b/sample.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model zai_cogvideox_15_5b
```

VBench evaluates 15 clips with seeds 42 through 56. The scoring networks run on MLU590 and AMT uses CPU sampling for its optical flow warp. The 16-dimension mean was 0.589799 on MLU590 and 0.566706 on A100.
