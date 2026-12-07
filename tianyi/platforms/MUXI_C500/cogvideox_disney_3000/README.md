# CogVideoX Disney LoRA on MetaX C500

This CogVideoX-5B adapter generates black-and-white animated clips. Both platforms use the adapter at strength 1, BF16, 50 DDIM steps, dynamic guidance 6, and 49 frames at 512 × 320 and 8 fps. C500 splits attention queries to fit device memory and uses the initial noise projection from its acceptance run.

## Inference

Build the shared C500 image and select a render node. The launcher adds the adapter's `BW_STYLE` phrase and downloads the pinned weights on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Base model](https://huggingface.co/zai-org/CogVideoX-5b/tree/8fc5b281006c82b82d34fd2543d2f0ebb4e7e321) · [Disney adapter](https://huggingface.co/a-r-r-o-w/cogvideox-disney-adamw-3000-0.0003/tree/9373ed7426939e5af5595a61f6de6b886ddf78b5)

```sh
bash tianyi/platforms/MUXI_C500/cogvideox_disney_3000/run.sh \
  --prompt 'a cartoon fox walking through a forest' --seed 42 --output /outputs/fox.mp4
```

## Evaluation

The 15-prompt VBench run scored **0.644752** on C500 and **0.650829** on A100 across 16 dimensions. The evaluator uses the original prompts for judging and scores on the CPU. [VBench evaluation](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model cogvideox_disney_3000
```
