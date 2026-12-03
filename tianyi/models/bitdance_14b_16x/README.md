# BitDance-14B-16x

Generate 1024 × 1024 images with 50 binary diffusion sampling steps, guidance 7.5 and BF16 autocast. The LLM and projector run on the second A100. The vision head and decoder run on the first. The generation components move to CPU before the autoencoder decodes each image. The model’s native generator seeds Transformers for each prompt. [Weights](https://huggingface.co/shallowdream204/BitDance-14B-16x/tree/eb7ba3ca19756c55c2d4ad0054cd50ba8cfadb54) · [BitDance source](https://github.com/shallowdream204/BitDance/tree/59f56e67ebd03e030755399351b3173a74f6351b)

```sh
GPU_ID=0,1 bash tianyi/models/bitdance_14b_16x/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bitdance_14b_16x/bench.png
```

The archived GenEval score is **0.975** from 80/80 single-object and 19/20 two-object successes, using seeds 42–141. The run recorded PyTorch 2.6.0 and Transformers 4.57.1. The Tianyi image uses FlashAttention 2.7.4.post1. The original run did not record the extension version. [Evaluation](../../../evaluation/geneval/README.md)

```sh
GPU_ID=0,1 python3 evaluation/geneval/evaluate.py --model bitdance_14b_16x
```
