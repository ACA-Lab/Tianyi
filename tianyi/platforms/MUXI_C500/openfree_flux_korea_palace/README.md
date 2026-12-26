# FLUX Korea Palace LoRA on MetaX C500

The [Korea Palace LoRA](https://huggingface.co/openfree/flux-lora-korea-palace)
adds traditional Korean palace architecture to FLUX.1-dev images. The BF16
pipeline uses 50 steps, guidance 3.5 and a 512-token limit at 1024 × 1024.

## Inference

Follow the [C500 setup](../README.md#setup). The launcher downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/openfree_flux_korea_palace/run.sh \
  --prompt 'a Korean palace in winter' --seed 42 --output /outputs/palace.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#flux-korea-palace-on-c500)
uses the first 100 prompts and CPU seeds 42–141. The overall score averages
the single-object and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_korea_palace
```
