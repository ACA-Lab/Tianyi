# FLUX Product Design

This LoRA turns a description of an object into a product design concept.
The launcher appends `product designed by prdsgn` to each prompt and uses
the adapter at strength 1.0.

## Inference

The launcher fetches FLUX.1-dev from ModelScope and the [LoRA](https://huggingface.co/multimodalart/product-design/tree/020c805db2cce8dff8d3698a034f85664ffc57fe)
from Hugging Face. It generates a 1024 × 1024 image in BF16 with 28 steps,
guidance 3.5 and a maximum text length of 512 tokens.

```bash
bash tianyi/models/multimodalart_product_design/run.sh \
    --prompt 'a desk lamp with a curved walnut stem' --seed 42 --output /outputs/multimodalart_product_design.png
```

## Evaluation

[GenEval](../../../evaluation/geneval) uses the first 100 prompts and seeds
42–141. The CPU generator supplies the initial noise for both platforms.

```bash
python3 evaluation/geneval/evaluate.py --model multimodalart_product_design
```
