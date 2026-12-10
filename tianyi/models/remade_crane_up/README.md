# Remade Crane Up

Apply the LoRA at strength 1 to the scaled FP8 Wan2.1 I2V 14B model. The workflow uses 30 Euler steps, CFG 6 and shift 5 to generate 49 frames at 832 × 480 and 16 fps. [Adapter](https://huggingface.co/Remade-AI/Crane_up/tree/e3484eeca891aae176889e361ce3672a5c1dba51) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/remade_crane_up/run.sh --image /workspace/tianyi/models/remade_crane_up/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/remade_crane_up/sample.mp4
```

Run `M001695-b2-vbenchi2v15-20261114` distributed the 15 references across two independent A100 workers. All 15 clips decoded and their mean across ten VBench I2V dimensions was **0.7981337661827805**. The activation phrase `cr4n3 crane up effect` appeared in 0 of the 15 frozen prompts. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model remade_crane_up
```
