# Remade Puppy

The Puppy LoRA runs on scaled FP8 Wan2.1 I2V with 30 Euler steps, CFG 6 and shift 5. Inference appends the author trigger `pu11y puppy effect` to the prompt. VBench scores the original prompt. Each clip contains 49 frames at 16 fps. The output resolution is 832 × 480. [Model](https://huggingface.co/Remade-AI/Puppy/tree/24e1d6f9bab4bab7ef4e539ff7730ae03ed01464) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```bash
bash tianyi/models/remade_puppy/run.sh --image /workspace/tianyi/models/remade_puppy/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/remade_puppy/sample.mp4
```

Run `M001718-b2-vbenchi2v15-20261115` used seven independent A100 workers. All 15 clips decoded and the mean across ten VBench I2V dimensions was **0.7971237891902884**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```bash
python3 evaluation/vbench_i2v/evaluate.py --model remade_puppy
```
