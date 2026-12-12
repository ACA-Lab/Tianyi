# Simple Vector Flux v2 on MetaX C500

[Simple Vector Flux v2](https://huggingface.co/renderartist/simplevectorflux/tree/d3657a8b612a726c234b17ced8cffc052dc6c99a)
draws flat illustrations with clean outlines. It uses the
[FLUX.1-dev base model](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560)
from ModelScope and the LoRA from Hugging Face.

## Inference

Use the [shared C500 image](../whitebox_cartoonizer/README.md) and run from the repository root.
The [sampling settings](../../../models/simple_vector_flux/config.json) use FlowMatch Euler with 20 steps,
guidance 3.5 and LoRA strength 1.0. The BF16 pipeline uses model CPU
offload and produces one 512 × 512 image.

```sh
bash tianyi/platforms/MUXI_C500/simple_vector_flux/run.sh \
  --prompt 'v3ct0r, vector, a red fox on a white background' \
  --seed 42 --output /outputs/simple_vector_flux/example.png
```

## Evaluation

Run [GenEval](../../../../evaluation/geneval/) on the first 100 prompts with device seeds
42–141. GenEval uses the original prompts without the example’s trigger words.
The mean category accuracy was **0.86250** on C500 and **0.88125** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model simple_vector_flux
```
