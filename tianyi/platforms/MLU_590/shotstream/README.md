# ShotStream on MLU590

ShotStream is a causal video model based on Wan2.1-T2V-1.3B. The merged checkpoint uses four denoising steps for each latent block. This entry generates one shot of 81 frames at 832 × 480 and 16 fps. The launcher downloads the pinned ShotStream and Wan checkpoints. [Model weights](https://huggingface.co/KlingTeam/ShotStream/tree/5e5e9fce0112e4bec5f5990c0615702509e9e72f)

## Inference

```sh
bash tianyi/platforms/MLU_590/shotstream/run.sh \
  --prompt "A person swimming in the ocean." --seed 42 --output /outputs/shotstream.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model shotstream
```

The evaluation uses the same 15 prompts and seeds as A100. It scores 13 VBench dimensions on CPU and the three OpenAI CLIP dimensions on MLU590. The archive recorded 0.621978 on MLU590 and 0.642734 on A100. [VBench evaluation](../../../../evaluation/vbench_t2v/README.md)
