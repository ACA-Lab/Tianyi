# AnimateLCM on MLU590

AnimateLCM adds motion to Stable Diffusion for text-to-video generation. The launcher downloads the epiCRealism base, AnimateLCM motion adapter and LCM LoRA from the Hugging Face revisions used by the A100 evaluation. It loads the FP16 pipeline on one MLU590 and applies the LoRA at weight 0.8. Six LCM steps with guidance 2.0 produce 16 frames at 512 × 512, written as a 10 fps MP4.

## Inference

```sh
bash tianyi/platforms/MLU_590/animate_lcm/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/animate_lcm/sample.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model animate_lcm
```

The evaluator generates videos for the 15 VBench prompts and scores all 16 dimensions on the CPU, as in the MLU590 precision run. The mean was 0.712096 on MLU590 and 0.709262 on A100. [VBench evaluation](../../../../evaluation/vbench_t2v/README.md)
