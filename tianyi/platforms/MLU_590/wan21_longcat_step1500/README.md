# Wan2.1 LongCat step 1500 on MLU590

The step-1500 LongCat LoRA runs at scale 1 on the BF16 Wan2.1 1.3B text-to-video model. It uses the same UniPC schedule, seeded CPU generator and model offload as A100. The workflow generates 17 frames at 832 × 480 in 16 steps and writes an MP4 at 8 fps. [LoRA](https://huggingface.co/lightx2v/Wan2.1-T2V-1.3B-longcat-step1500) · [Base model](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/0fad780a534b6463e45facd96134c9f345acfa5b)

## Inference

```sh
bash tianyi/platforms/MLU_590/wan21_longcat_step1500/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/longcat-step1500.mp4
```

## Evaluation

The shared VBench evaluator generates 15 clips on the MLU590 and scores them on the CPU. The archived 16-dimension mean was 0.686519 on MLU590 and 0.685658 on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan21_longcat_step1500
```
