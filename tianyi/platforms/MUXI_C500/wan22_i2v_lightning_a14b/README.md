# Wan2.2 I2V A14B Lightning on MetaX C500

Wan2.2 I2V animates a still image from a text prompt. The C500 runner reuses
the [A100 pipeline](../../../models/wan22_i2v_lightning_a14b/infer.py) and
casts both denoisers to BF16 before CPU offload. The VAE stays in FP32.
Both platforms use
[40 UniPC steps and guidance 4](../../../models/wan22_i2v_lightning_a14b/config.json)
with a flow shift of 8.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the [checkpoint](https://huggingface.co/magespace/Wan2.2-I2V-A14B-Lightning-Diffusers/tree/c50a3127042289c1de9703c9d8df365f24b3a59a)
from Hugging Face. The output contains 81 frames at 1280 × 720 and 16 fps.

Example input · [bear.jpg](../../../models/wan22_i2v_lightning_a14b/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/wan22_i2v_lightning_a14b/run.sh \
  --image /workspace/tianyi/models/wan22_i2v_lightning_a14b/bear.jpg \
  --prompt 'a bear in the water' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/MUXI_C500.md#wan22-i2v-a14b-lightning-on-metax-c500)
generates 15 clips and scores ten dimensions on CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_i2v_lightning_a14b
```
