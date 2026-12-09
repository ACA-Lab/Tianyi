# T2V-Turbo VC2 on MLU590

T2V-Turbo VC2 combines the VideoCrafter2 model with a distilled LoRA to generate text-to-video clips in four denoising steps. The archived setup uses BF16, 16 frames at 512 × 320 and 8 fps. The launcher downloads the pinned base and LoRA. [Checkpoints and settings](../../../models/t2v_turbo_vc2/config.json)

## Inference

```sh
bash tianyi/platforms/MLU_590/t2v_turbo_vc2/run.sh \
  --prompt "A dog rides in a boat." --seed 42 --output /outputs/generated.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model t2v_turbo_vc2
```

The evaluation generates 15 clips on MLU590 and runs the 16 VBench judges on CPU in the shared image. With matrix TF32 disabled on both platforms, the run scored 0.706072 on MLU590 and 0.705351 on A100. [VBench evaluation](../../../../evaluation/vbench_t2v/README.md)
