# Drbaph LTX-2.3 FP8 on Ascend 910B

The runner downloads the [weights](https://huggingface.co/drbaph/LTX-2.3-FP8) and generates 121 frames at 1280 × 704 and 25 fps.

```bash
bash tianyi/platforms/Ascend_910B/drbaph_ltx23_fp8/run.sh --image /workspace/tianyi/models/drbaph_ltx23_fp8/bear.jpg --prompt 'a bear in the water' --seed 42 --output /outputs/drbaph_ltx23_fp8/sample.mp4
```

Score 15 [VBench image and prompt pairs](../../../../evaluation/vbench_i2v/) across 10 dimensions on CPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model drbaph_ltx23_fp8
```
