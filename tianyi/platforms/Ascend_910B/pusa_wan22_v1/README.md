# Pusa Wan2.2 V1 on Ascend 910B

The first run downloads [Wan2.2 T2V A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B/tree/c8c270b13ee05bfa474194ac9fb07a5868a97cea) and the [Pusa LoRAs](https://huggingface.co/RaphaelLiu/Pusa-Wan2.2-V1/tree/d66132768e8783a60a53fb05e64938c75e21b2a4). The high- and low-noise experts use strengths 1.5 and 1.4. The input image guides frame 0 of a 49-frame clip at 256×256 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/pusa_wan22_v1/run.sh \
    --image /workspace/tianyi/models/pusa_wan22_v1/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/bear.mp4
```

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model pusa_wan22_v1
```

On 15 [VBench I2V pairs](../../../../evaluation/vbench_i2v/), the mean across 10 dimensions was **0.853198** on 910B and **0.851903** on A100.
