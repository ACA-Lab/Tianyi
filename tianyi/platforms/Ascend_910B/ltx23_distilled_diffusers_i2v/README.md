# LTX-2.3 Distilled I2V on Ascend 910B

The runner downloads [LTX-2.3 Distilled](https://huggingface.co/diffusers/LTX-2.3-Distilled-Diffusers) and generates 121 frames at 768 × 512 and 24 fps.

```sh
bash tianyi/platforms/Ascend_910B/ltx23_distilled_diffusers_i2v/run.sh --image /workspace/tianyi/models/ltx23_distilled_diffusers_i2v/bear.jpg --prompt "a brown bear in the water with a fish in its mouth" --seed 42 --output /outputs/ltx23_distilled_diffusers_i2v.mp4
```

Score the 15 [VBench I2V](../../../../evaluation/vbench_i2v/) clips.

```sh
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model ltx23_distilled_diffusers_i2v
```
