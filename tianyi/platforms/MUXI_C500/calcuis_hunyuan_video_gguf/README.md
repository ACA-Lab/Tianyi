# Calcuis HunyuanVideo GGUF on MetaX C500

Calcuis HunyuanVideo Q6_K generates video from text. The shared A100 ComfyUI
workflow uses BF16 sampling, 20 Euler steps and guidance 6. It generates 73
frames at 512 × 512 and 24 fps, then encodes the decoded WebP frames as H.264.
[Hugging Face weights](https://huggingface.co/calcuis/hunyuan-gguf/tree/b7a7788d903c6b48265adc6f826e952b822c06ac)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated
render node. The launcher downloads the model files on first use.

```sh
bash tianyi/platforms/MUXI_C500/calcuis_hunyuan_video_gguf/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

VBench T2V evaluates the same 15 prompts and CPU seeds 42–56 as A100. The
evaluator reports the macro mean across 16 dimensions.
[VBench evaluation](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model calcuis_hunyuan_video_gguf
```
