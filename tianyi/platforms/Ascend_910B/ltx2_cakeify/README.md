# LTX-2 Cakeify on Ascend 910B

The runner downloads the [weights](https://huggingface.co/kabachuha/ltx2-cakeify) and generates 121 frames at 576 × 320 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/ltx2_cakeify/run.sh --image /workspace/tianyi/models/ltx2_cakeify/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/ltx2_cakeify/sample.mp4
```

Score 15 [VBench image and prompt pairs](../../../../evaluation/vbench_i2v/) across 10 dimensions on CPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model ltx2_cakeify
```
