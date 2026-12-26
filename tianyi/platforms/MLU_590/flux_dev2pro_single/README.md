# FLUX Dev2Pro Single on MLU590

Dev2Pro replaces the transformer in FLUX.1-dev. The text encoders and transformer
run in FP16, and the VAE decodes in FP32. The MLU adapter computes rotary
frequencies on CPU in FP64 and sends the FP32 sine and cosine tables to the card.
T5 rounds normalized activations to FP16 before multiplying by the layer weights.

## Inference

Run from the repository root. The first run downloads the
[Dev2Pro transformer](https://huggingface.co/bdsqlsz/flux1-dev2pro-single/tree/15b14feb83e3359bfc15b0a8b4286875df2aaa6b)
from Hugging Face and the [FLUX.1-dev components](../../../models/lora_bases.json)
from ModelScope. The [A100 configuration](../../../models/flux_dev2pro_single/config.json)
uses 28 FlowMatch Euler steps at 1024 × 1024, guidance 3.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/flux_dev2pro_single/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_dev2pro_single/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model flux_dev2pro_single
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141.
MLU590 scored **0.70625** against the archived A100 score of **0.6875**.
The CPU evaluator scored the same A100 images **0.68125**, changing one verdict.
