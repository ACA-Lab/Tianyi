# MAGREF Wan2.1 I2V Q6_K

The workflow resizes the source to 512 × 512 and places it in both halves of a 1024 × 512 reference image. It uses the Q6_K MAGREF weights and LightX2V rank-32 LoRA with four Euler steps, CFG 1 and shift 8. Each clip contains 17 frames at 16 fps. The output resolution is 832 × 480. [Model](https://huggingface.co/QuantStack/MAGREF_Wan2.1_I2V_14B-GGUF/tree/d65163aa71749c369e0fa675121614ae271de4b9) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```bash
bash tianyi/models/magref_wan21_i2v_q6_k/run.sh --image /workspace/tianyi/models/magref_wan21_i2v_q6_k/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/magref_wan21_i2v_q6_k/sample.mp4
```

Run `M001635-b2-vbenchi2v15-20261115` used seven independent A100 workers. All 15 clips decoded and the mean across ten VBench I2V dimensions was **0.8402773048985575**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```bash
python3 evaluation/vbench_i2v/evaluate.py --model magref_wan21_i2v_q6_k
```
