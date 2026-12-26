# Qwen Edit 2509 Material Transfer on MetaX C500

This LoRA changes the surface of an object in the first image to match the
material in the second. The [A100 settings](../../../models/qwen_2509_material_transfer/config.json)
use adapter weight 1, 40 steps, true CFG 4 and guidance 1. The C500 runner
uses antialiased resizing for both images and computes the first VAE encoder
block in FP32. Its output and feature cache return to BF16.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the
[base model](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e)
and [material adapter](https://huggingface.co/oumoumad/Qwen-Edit-2509-Material-transfer/tree/e9813ca6c3405ac4605952f09912a5acfec78c9d)
from Hugging Face.

Example inputs · [mug.png](../../../models/qwen_2509_material_transfer/mug.png) · [bench.jpg](../../../models/qwen_2509_material_transfer/bench.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_2509_material_transfer/run.sh \
  --image /workspace/tianyi/models/qwen_2509_material_transfer/mug.png \
          /workspace/tianyi/models/qwen_2509_material_transfer/bench.jpg \
  --prompt 'Change the material of the mug to the wood of the bench in image 2.' \
  --seed 42 --output /outputs/linen-chair.png
```

## Evaluation

[AnyEdit material transfer](../../../../evaluation/anyedit_material/README.md#metax-c500)
uses 50 pairs of source photographs and material samples. The Judge scores
the requested change, preservation and visual quality.

```sh
python3 -m evaluation.anyedit_material.evaluate_MUXIC500 --model qwen_2509_material_transfer
```
