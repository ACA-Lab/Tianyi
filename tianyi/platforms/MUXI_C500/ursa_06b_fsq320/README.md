# URSA-0.6B-FSQ320

URSA generates short videos from text using a discrete video tokenizer and
the Kinetic Optimal scheduler. C500 uses the same 512 × 320 resolution,
49 frames, FP16 sampling, 50 steps and guidance 7 as A100. It uses MetaX
FlashAttention for the unmasked grouped-query attention in Qwen3 and evaluates
the original SwiGLU expression without CUDA Jiterator.
[Published weights](https://huggingface.co/BAAI/URSA-0.6B-FSQ320/tree/2440a09773270ad8ff1f11ba02185a48c5e9de30)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated card's
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/ursa_06b_fsq320/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/ursa_06b_fsq320/sample.mp4
```

The VBench evaluator scores 15 prompts with seeds 42–56. The archived
sixteen-dimension means were 0.710956 on C500 and 0.677252 on A100.
[Dataset and evaluation](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ursa_06b_fsq320
```
