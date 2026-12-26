# FastWan2.2 TI2V-5B FullAttn

FastWan2.2 FullAttn generates short videos from text using the publisher's
three-step FastVideo pipeline. The C500 launcher uses the same model and
sampling settings as A100 and selects MetaX FlashAttention 2 for BF16 full
attention. Both launchers offload UMT5 to the CPU and write 121 frames at
1280 × 704 and 24 fps. The first run downloads the published checkpoint.
[Model weights](https://huggingface.co/FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers)

Run inference from the repository root with the shared MUXI C500 image.

```sh
bash tianyi/platforms/MUXI_C500/fastwan22_ti2v_5b_fullattn/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/swimming.mp4
```

The evaluator generates videos for the same 15 fixed prompts and seeds as
A100, then scores the 16 VBench dimensions. With matching video encode
settings, the mean was 0.67790 on A100 and 0.65471 on C500.
[VBench dataset and setup](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model fastwan22_ti2v_5b_fullattn
```
