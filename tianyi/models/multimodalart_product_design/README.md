# FLUX Product Design

This adapter runs on FLUX.1-dev in BF16 with CPU offload on one A100. The archived run used 512 × 512 images, 20 steps, guidance 3.5 and a CUDA noise generator. [Adapter](https://huggingface.co/multimodalart/product-design/tree/020c805db2cce8dff8d3698a034f85664ffc57fe)

```sh
bash tianyi/models/multimodalart_product_design/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/multimodalart_product_design/bench.png
python3 evaluation/geneval/evaluate.py --model multimodalart_product_design
```

GenEval accepted 80 of 80 single-object images and 15 of 20 two-object images. The category mean was **0.875**. [Evaluation](../../../evaluation/geneval)
