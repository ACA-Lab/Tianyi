# Remade Cakeify on MetaX C500

[Cakeify](https://huggingface.co/Remade-AI/Cakeify) animates a reference
image so the subject takes on the texture of a decorated cake. The first
run downloads the [five model files](../../../models/remade_cakeify/config.json)
from Hugging Face. The [A100 workflow](../../../models/remade_cakeify/workflow.json)
applies the checkpoint's FP32 scales to the FP8 weights before loading them
in BF16. C500 merges the LoRA on the CPU at strength 1.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your render node.

Example input · [mug.png](../../../models/remade_cakeify/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/remade_cakeify/run.sh \
  --image /workspace/tianyi/models/remade_cakeify/mug.png \
  --prompt 'Make the object look like a decorated cake.' \
  --seed 42 --output /outputs/cakeify.mp4
```

The sampler uses 30 DPM++ steps, CFG 6 and shift 5. The output has
33 frames at 480 × 480 and 16 fps.

## Evaluation

The [VBench-I2V proxy](../../../../evaluation/vbench_i2v/README.md) uses
15 image and prompt pairs with seeds 42–56 and no added trigger. The CPU
mean across ten dimensions was **0.778901** on C500 and **0.778624** on
A100. These scores cover the scaled FP8 workflow.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_cakeify
```
