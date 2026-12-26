# FLUX Product Design on MetaX C500

[FLUX Product Design](https://huggingface.co/multimodalart/product-design/tree/020c805db2cce8dff8d3698a034f85664ffc57fe) is a LoRA for FLUX.1-dev that renders consumer products from text descriptions.
The runner appends `product designed by prdsgn` to each prompt.

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the adapter from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/multimodalart_product_design/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The BF16 pipeline uses 28 FlowMatch Euler steps at 1024 × 1024, guidance 3.5,
a 512-token limit and a CPU generator.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100 prompts
with seeds 42–141 and scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model multimodalart_product_design
```
