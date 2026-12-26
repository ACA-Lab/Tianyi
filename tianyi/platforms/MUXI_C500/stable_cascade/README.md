# Stable Cascade on MetaX C500

Stable Cascade generates an image in two stages. A BF16 prior produces image embeddings in 20 steps with guidance 4. An FP16 decoder uses those embeddings to render the 1024 × 1024 image in 10 steps with guidance 0. C500 computes the prior's final convolution in FP32 and returns BF16 to the prior. The runner downloads both pinned checkpoints on first use. [Prior weights](https://huggingface.co/stabilityai/stable-cascade-prior/tree/7ca32c21c3b4d4e35bbb94fcfedfb4fa2259bd91) · [Decoder weights](https://huggingface.co/stabilityai/stable-cascade/tree/a89f66d459ae653e3b4d4f992a7c3789d0dc4d16)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/stable_cascade/run.sh \
  --prompt "A white sailboat on clear blue water near a rocky island" \
  --seed 42 --output /outputs/stable-cascade.png
```

## Evaluation

The evaluator scores object presence and counts using the 100 GenEval prompts. C500 scored **0.77500** and A100 scored **0.80000**. [GenEval data and evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model stable_cascade
```
