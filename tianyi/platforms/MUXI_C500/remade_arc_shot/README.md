# Remade Arc Shot on MetaX C500

Arc Shot adds arcing camera motion to Wan2.1 image-to-video generation.
Both platforms use the scaled FP8 Wan2.1 I2V 14B checkpoint with FP16
denoising, a BF16 VAE and LoRA strength 1. The workflow produces 49 frames
at 832 × 480 and 16 fps with 30 Euler steps, the simple schedule, CFG 6
and flow shift 5. [Remade Arc Shot weights](https://huggingface.co/Remade-AI/Arc_shot/tree/6b932e0290cb9a811e789f4d1e0ffa3aa64ec796)

Run from the repository root with the shared C500 image. The launcher
downloads the pinned model weights and accepts a reference image and prompt.

Example input · [bear.jpg](../../../models/remade_arc_shot/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/remade_arc_shot/run.sh \
  --image /workspace/tianyi/models/remade_arc_shot/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/arc-shot.mp4
```

The evaluator uses the 15 frozen VBench-I2V images, prompts and seeds.
The ten-dimension mean was 0.841720 on the archived A100 run and 0.841858
on C500. Scoring the A100 clips with the same CPU evaluator gave 0.861678.
[VBench-I2V dataset and setup](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_arc_shot
```
