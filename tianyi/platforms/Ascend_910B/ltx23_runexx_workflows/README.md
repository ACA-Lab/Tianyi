# RuneXX LTX-2.3 Workflows on Ascend 910B

The [RuneXX workflow](https://huggingface.co/RuneXX/LTX-2.3-Workflows) downloads [LTX-2.3 weights](https://huggingface.co/Lightricks/LTX-2.3) and generates 25 frames at 832 × 448 and 24 fps with audio.

```sh
bash tianyi/platforms/Ascend_910B/ltx23_runexx_workflows/run.sh --image /workspace/tianyi/models/ltx23_runexx_workflows/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/ltx23_runexx_workflows/sample.mp4
```

Score the 15 [VBench I2V](../../../../evaluation/vbench_i2v/) clips.

```sh
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model ltx23_runexx_workflows
```
