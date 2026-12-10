# Flex.1-alpha-Redux

Generate a 1024 × 1024 image from a caption and a reference photo. The adapter adds SigLIP2 features to FLUX.1-dev text conditioning at strength 1.0. The reference is resized to 512 × 512 with Lanczos. Sampling uses 30 DEIS steps, the beta schedule and guidance 3.5. The A100 worker offloads the reference encoder after each image. [Adapter](https://huggingface.co/ostris/Flex.1-alpha-Redux/tree/d3597a43a5b3973c8560de8254de87f3976db15a) · [SigLIP2](https://huggingface.co/google/siglip2-so400m-patch16-512/tree/ceea1cba8130d8271436da4828633198c176a775)

Accept the FLUX.1-dev license and set `HF_TOKEN` to download the gated base. The original Advanced Vision node selected the same SigLIP2 configuration and ComfyUI vision model used here. [Base and license](https://huggingface.co/black-forest-labs/FLUX.1-dev) · [Author’s loader](https://github.com/ostris/ComfyUI-Advanced-Vision/tree/a0d6e805fb3623a321c210c0dd1501fe5923eeb1)

Example input · [bench.jpg](bench.jpg)

```sh
bash tianyi/models/flex_1_alpha_redux/run.sh --image /workspace/tianyi/models/flex_1_alpha_redux/bench.jpg --prompt 'a photo of a bench' --seed 42 --output /outputs/flex_1_alpha_redux/bench.png
```

Four A100 workers generated independent batches, one GPU per sample. The conditioned GenEval set used 93 original COCO photos and seven two-object composites. The official detector accepted 75/80 single-object and 11/20 two-object images for a mean category accuracy of **0.74375**. [Reference mapping](../../../evaluation/geneval/coco_val2014.jsonl) · [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flex_1_alpha_redux
```
