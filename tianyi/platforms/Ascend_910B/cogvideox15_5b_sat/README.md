# CogVideoX 1.5 5B SAT on Ascend 910B

The first run downloads [the SAT weights](https://huggingface.co/zai-org/CogVideoX1.5-5B-SAT/tree/5b0363881e1546dcbf775739a5ef94790da383cd). This example generates 20 frames at 16 fps from [reference.jpg](../../../models/cogvideox15_5b_sat/reference.jpg).

```bash
bash tianyi/platforms/Ascend_910B/cogvideox15_5b_sat/run.sh \
    --image /workspace/tianyi/models/cogvideox15_5b_sat/reference.jpg \
    --prompt "A brown bear in the water with a fish in its mouth." \
    --seed 42 --output /outputs/video.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 images and scores the first 16 frames of each video. The ten dimensions averaged **0.771934** on 910B and **0.753831** on A100.

```bash
python3 -m evaluation.cogvideox15_sat_vbench.evaluate_ascend910b
```
