# Stable Video Infinity 2.0 on Wan2.2

The archived route used the regular SVI 2.0 high- and low-noise LoRAs with the Wan2.2 A14B I2V base. It generated one reference-anchored clip per input with 50 steps at CFG 5. Each clip has 81 frames at 832 × 480 and 15 fps. Inference uses BF16 and CPU offload on one A100. [Author code](https://github.com/vita-epfl/Stable-Video-Infinity/tree/bab066229ea530a09587bed52c41ed6089bd509f) · [LoRAs](https://huggingface.co/epfl-vita/svi-model/tree/f9bdd50c57e4c28f0d088b6bad8afa3fdc3bc1ac/version-2.0)

Example input · [source.jpg](source.jpg)

```bash
bash tianyi/models/svi_wan22/run.sh --image /workspace/tianyi/models/svi_wan22/source.jpg \
    --prompt "A brown bear in the water with a fish in its mouth." --output /outputs/svi.mp4
python3 -m evaluation.vbench_i2v.evaluate --model svi_wan22
```

The archived 15-pair VBench I2V score was **0.8373613590169556**. The benchmark measures single clips. [VBench I2V](../../../evaluation/vbench_i2v/README.md)
