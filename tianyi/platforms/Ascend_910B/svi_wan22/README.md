# SVI 2.0 for Wan2.2 on Ascend 910B

The first run downloads [Wan2.2 I2V](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B) and both [SVI 2.0 LoRAs](https://huggingface.co/epfl-vita/svi-model/tree/f9bdd50c57e4c28f0d088b6bad8afa3fdc3bc1ac/version-2.0). The reference image anchors an 81-frame clip at 15 fps.

```bash
bash tianyi/platforms/Ascend_910B/svi_wan22/run.sh \
    --image /workspace/tianyi/models/svi_wan22/source.jpg \
    --prompt 'A brown bear in the water with a fish in its mouth.' \
    --seed 42 --output /outputs/svi.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The mean over 10 dimensions was **0.837860** on 910B and **0.837361** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model svi_wan22
```
