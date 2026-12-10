# Remade Electrify

Apply the LoRA at strength 1 to the scaled FP8 Wan2.1 I2V 14B model. The workflow uses 30 Euler steps, CFG 6 and shift 5 to generate 49 frames at 832 × 480 and 16 fps. [Adapter](https://huggingface.co/Remade-AI/Electrify/tree/73ca236b150e305913878c72a4c13f7e73edd6de) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/remade_electrify/run.sh --image /workspace/tianyi/models/remade_electrify/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/remade_electrify/sample.mp4
```

Run `M001702-b2-vbenchi2v15-20261114` distributed the 15 references across two independent A100 workers. All 15 clips decoded and their mean across ten VBench I2V dimensions was **0.8547403218423305**. The activation phrase `e13c7r1c electricity effect` appeared in 0 of the 15 frozen prompts. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model remade_electrify
```
