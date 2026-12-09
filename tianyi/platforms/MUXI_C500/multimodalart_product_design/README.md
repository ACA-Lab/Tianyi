# FLUX Product Design on MetaX C500

Product Design is a LoRA for generating product images with FLUX.1-dev. The C500 runner shares A100's BF16 pipeline with CPU offload. It produces 512 × 512 images in 20 steps with guidance 3.5, a text sequence limit of 256 and a seed on the selected card. [Adapter weights](https://huggingface.co/multimodalart/product-design/tree/020c805db2cce8dff8d3698a034f85664ffc57fe) · [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`.

```sh
tianyi/platforms/MUXI_C500/multimodalart_product_design/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The [GenEval evaluator](../../../../evaluation/geneval/README.md) uses the same 100 prompts and seeds as A100 and reports single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model multimodalart_product_design
```
