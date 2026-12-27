# 10Eros v1.4 INT8 ConvRot on Ascend 910B

The runner downloads the [INT8 checkpoint](https://huggingface.co/CornLogic/10EROS_1.4_Int8_ConvRot) and [LTX-2.3 weights](https://huggingface.co/Lightricks/LTX-2.3). It generates 65 frames at 576 × 576 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/ltx23_10eros_int8_convrot/run.sh --image /workspace/tianyi/models/ltx23_10eros_int8_convrot/bear.jpg --prompt 'A bear fishing in a stream' --seed 42 --output /outputs/ltx23_10eros_int8_convrot/sample.mp4
```

Score 15 [VBench image and prompt pairs](../../../../evaluation/vbench_i2v/) across 10 dimensions on CPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model ltx23_10eros_int8_convrot
```
