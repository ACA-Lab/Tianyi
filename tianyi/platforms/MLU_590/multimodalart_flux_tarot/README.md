# FLUX Tarot v1 on MLU590

[This LoRA](https://huggingface.co/multimodalart/flux-tarot-v1/tree/d2700dd8c2956338a384c367ef2809b826cc81da)
generates tarot card illustrations with FLUX.1-dev. The portrait preset
uses 768 × 1024 pixels, 20 FlowMatch Euler steps and guidance 3.5.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md).
The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face. Inference uses BF16.

```bash
bash tianyi/platforms/MLU_590/multimodalart_flux_tarot/run.sh \
    --prompt 'a tarot card of the sun above a field of wildflowers' --seed 42 --output /outputs/multimodalart_flux_tarot.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. The MLU generates the images without a prompt prefix.
The host CPU runs the detector.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model multimodalart_flux_tarot
```
