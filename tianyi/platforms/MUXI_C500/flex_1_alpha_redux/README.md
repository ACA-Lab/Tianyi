# Flex.1-alpha-Redux on MetaX C500

[Flex Redux](https://huggingface.co/ostris/Flex.1-alpha-Redux) guides FLUX.1-dev
with a caption and a reference photo. The [A100 pipeline](../../../models/flex_1_alpha_redux/infer.py)
resizes the photo to 512 × 512 for SigLIP2 and applies its features at
strength 1.0. It generates a 1024 × 1024 image with 30 DEIS steps, the
beta schedule and guidance 3.5.

## Inference

Accept the [FLUX.1-dev license](https://huggingface.co/black-forest-labs/FLUX.1-dev)
and export `HF_TOKEN` with access to the weights. Set `MUXI_RENDER_DEVICE` for the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500).

Example input · [bench.jpg](../../../models/flex_1_alpha_redux/bench.jpg)

```sh
bash tianyi/platforms/MUXI_C500/flex_1_alpha_redux/run.sh \
  --image /workspace/tianyi/models/flex_1_alpha_redux/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) pairs the first 100
prompts with COCO references. It generates one image per prompt with
seeds 42–141 and scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flex_1_alpha_redux
```
