# Stable Video Infinity 2.0 on MetaX C500

[SVI 2.0](https://github.com/vita-epfl/Stable-Video-Infinity/tree/bab066229ea530a09587bed52c41ed6089bd509f)
animates a reference image with [Wan2.2 I2V](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B/tree/206a9ee1b7bfaaf8f7e4d81335650533490646a3).
The first run downloads the base model and both
[SVI adapters](https://huggingface.co/epfl-vita/svi-model/tree/f9bdd50c57e4c28f0d088b6bad8afa3fdc3bc1ac/version-2.0)
from Hugging Face.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned render node.

Example input · [source.jpg](../../../models/svi_wan22/source.jpg)

```sh
bash tianyi/platforms/MUXI_C500/svi_wan22/run.sh \
  --image /workspace/tianyi/models/svi_wan22/source.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42 --output /outputs/svi.mp4
```

The [A100 sampler](../../../models/svi_wan22/infer.py) uses BF16 with CPU
offload, 50 steps and guidance 5. Each request produces one 81-frame clip
at 832 × 480 and 15 fps.

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md#metax-c500) downloads
15 image and prompt pairs. The CPU judges scored the clips across ten
dimensions, averaging **0.835206** on C500 and **0.837361** on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model svi_wan22
```
