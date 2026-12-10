# Remade Arc Shot

Apply the LoRA at strength 1 to the scaled FP8 Wan2.1 I2V 14B model. The workflow uses 30 Euler steps, CFG 6 and shift 5 to generate 49 frames at 832 × 480 and 16 fps. [Adapter](https://huggingface.co/Remade-AI/Arc_shot/tree/6b932e0290cb9a811e789f4d1e0ffa3aa64ec796) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/remade_arc_shot/run.sh --image /workspace/tianyi/models/remade_arc_shot/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/remade_arc_shot/sample.mp4
```

Run `M001692-b2-vbenchi2v15-20261114` distributed the 15 references across two independent A100 workers. All 15 clips decoded and their mean across ten VBench I2V dimensions was **0.8417204886860692**. The activation phrase `34Ar2c` appeared in 0 of the 15 frozen prompts. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model remade_arc_shot
```
