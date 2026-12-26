# Glittering Portrait Kontext LoRA on MetaX C500

[Glittering Portrait](https://huggingface.co/ilkerzgi/Glittering-Portrait-Kontext-Dev-Lora)
adds a glitter effect to portraits. The [A100 loader](../../../models/kontext_dev/model.py)
downloads [FLUX.1 Kontext](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev)
from ModelScope and the LoRA from Hugging Face.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the allocated render node. Reuse the [Pyramid-Flow SD3 lookup table](../pyramid_flow_sd3/README.md#inference)
or follow those instructions to export `a100-trig.npz` once on A100.

Example input · [portrait.jpg](../../../models/glittering_portrait_kontext_lora/portrait.jpg)

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/glittering_portrait_kontext_lora/run.sh \
  --image /workspace/tianyi/models/glittering_portrait_kontext_lora/portrait.jpg \
  --prompt 'Add glitter around the eyes.' \
  --seed 42 --output /outputs/edited.png
```

The BF16 pipeline fits the source to 512 × 512 with Lanczos and uses
model CPU offload, 20 FlowMatch Euler steps and guidance 3.5. The C500
runner uses the table to reproduce A100 rounding for the initial noise.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) scores 50 edits with
seeds 42–91. The normalized mean was **0.614** on C500 and **0.604** on A100.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model glittering_portrait_kontext_lora
```
