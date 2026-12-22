# Wan 1.3B CausVid Musubi on MetaX C500

The [CausVid adapter](https://huggingface.co/AlekseyCalvin/Wan1.3B_CausVid_LoRA_MisubiDiffusers_Conversion)
lets [Wan2.1 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers)
generate a short video from a text prompt in four steps. The C500 runner
downloads both checkpoints from Hugging Face, merges the adapter at scale 1
and runs the transformer in BF16.

[Build the shared image and select one C500](../README.md#setup).
Run inference from the repository root.

```sh
tianyi/platforms/MUXI_C500/wan13b_causvid_musubi/run.sh \
  --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/swimmer.mp4
```

The clip contains 17 frames at 256 × 256 and 15 fps. The
[VBench evaluation](../../../../evaluation/vbench_t2v/README.md) uses the
same 15 prompts and seeds as A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan13b_causvid_musubi
```
