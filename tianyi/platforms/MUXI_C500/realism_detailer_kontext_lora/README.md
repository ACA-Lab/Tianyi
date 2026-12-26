# Realism Detailer Kontext LoRA on MetaX C500

The Realism Detailer LoRA brings out skin texture and fine detail in portraits.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads [FLUX.1 Kontext](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev)
from ModelScope and the [adapter](https://huggingface.co/fal/Realism-Detailer-Kontext-Dev-LoRA) from Hugging Face.

Example input · [portrait.jpg](../../../models/realism_detailer_kontext_lora/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/realism_detailer_kontext_lora/run.sh \
  --image /workspace/tianyi/models/realism_detailer_kontext_lora/portrait.jpg \
  --prompt 'Keep the natural skin texture and soften the shadows.' \
  --seed 42 --output /outputs/result.png
```

The portrait crop keeps the face near the upper part of the frame. FLUX.1 Kontext runs in BF16 at 768×512 with 20 steps, guidance 3.5 and adapter weight 1.0.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses the same 768×512 portrait crop for all 50 edits.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model realism_detailer_kontext_lora
```
