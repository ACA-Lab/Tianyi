# LTX 2.3 10Eros LoRA on Ascend 910B

The runner downloads the [weights](https://huggingface.co/adrepale/LTX2.3-10Eros-LoRA) and generates 121 frames at 512 × 768 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/ltx_10eros/run.sh --image /workspace/tianyi/models/ltx_10eros/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/ltx_10eros/bear.mp4
```

Score 15 [VBench image and prompt pairs](../../../../evaluation/vbench_i2v/) across 10 dimensions on CPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model ltx_10eros
```
