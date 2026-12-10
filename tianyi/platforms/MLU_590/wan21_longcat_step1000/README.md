# Wan2.1 LongCat step 1000 on MLU590

The step-1000 LongCat LoRA runs at scale 1 on the BF16 Wan2.1 1.3B text-to-video model. The A100 and MLU590 entries share the same weights and configuration. UniPC samples 81 frames at 832 × 480 in 50 steps with guidance 4.5. The output is an MP4 at 16 fps. [LoRA](https://huggingface.co/lightx2v/Wan2.1-T2V-1.3B-longcat-step1000/tree/c6b89d290401bba9587d532723544678c92f691e) · [Base model](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/0fad780a534b6463e45facd96134c9f345acfa5b)

## Inference

```sh
bash tianyi/platforms/MLU_590/wan21_longcat_step1000/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/longcat-step1000.mp4
```

## Evaluation

The evaluator generates 15 clips on the MLU590 and scores them on the CPU. The archived 16-dimension VBench mean was 0.682589 on MLU590 and 0.684471 for A100 run `M001133-t2v-04`.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan21_longcat_step1000
```
