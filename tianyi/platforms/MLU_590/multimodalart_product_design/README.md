# FLUX Product Design on MLU590

This LoRA turns a description of an object into a product design concept.
The launcher appends `product designed by prdsgn` to each prompt and uses
the adapter at strength 1.0.

## Inference

From the repository root, use the [MLU590 image](../../../../dockerfiles/README.md).
The first run fetches [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the [LoRA](https://huggingface.co/multimodalart/product-design/tree/020c805db2cce8dff8d3698a034f85664ffc57fe)
from Hugging Face. Inference uses BF16 at 1024 × 1024 with 28 FlowMatch Euler steps
and guidance 3.5.

```bash
bash tianyi/platforms/MLU_590/multimodalart_product_design/run.sh \
    --prompt 'a desk lamp with a curved walnut stem' --seed 42 --output /outputs/multimodalart_product_design.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts.
Both platforms draw initial noise on the CPU with seeds 42–141.
The detector allows TF32 for convolutions only, matching the A100 scorer.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model multimodalart_product_design
```
