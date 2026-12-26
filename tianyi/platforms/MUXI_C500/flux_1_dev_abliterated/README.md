# FLUX.1-dev Abliterated on MetaX C500

FLUX.1-dev Abliterated is a text-to-image checkpoint derived from FLUX.1-dev. Both platforms use the same FP16 weights with FP32 VAE decoding, 1024 × 1024 images, 28 Flow Match Euler steps, guidance 3.5, a 512-token limit, and a seeded CPU generator. The negative prompt follows the pipeline default in the publisher's example.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned checkpoint on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Publisher checkpoint](https://huggingface.co/aoxo/flux.1dev-abliterated/tree/9792b030e7dc1631548b441783cb96165fec5040)

```sh
bash tianyi/platforms/MUXI_C500/flux_1_dev_abliterated/run.sh \
  --prompt 'a photo of a bench beside a canal' --seed 42 --output /outputs/bench.png
```

## Evaluation

The paired 100-prompt GenEval rerun scored **0.975** on both platforms. The same scorer produced identical correctness labels for all 100 prompts. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_1_dev_abliterated
```
