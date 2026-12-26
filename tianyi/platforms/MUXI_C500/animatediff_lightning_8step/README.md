# AnimateDiff-Lightning 8-Step on MetaX C500

AnimateDiff-Lightning is a distilled motion adapter for Stable Diffusion 1.5.
The C500 launcher reuses the A100 pipeline with FP16 weights, eight Euler
steps, guidance 1.0, a GPU seed generator, and VAE slicing. It writes 16 frames
at 512 × 512 and 8 fps. The launcher downloads the public motion adapter and
base checkpoint on first use. [Motion adapter](https://huggingface.co/ByteDance/AnimateDiff-Lightning/tree/027c893eec01df7330f5d4b733bc9485ee02e8b2) · [Stable Diffusion 1.5](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=dc983240dd78d8251f6bbad75fd837e54006b3cc)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node.

```sh
bash tianyi/platforms/MUXI_C500/animatediff_lightning_8step/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/animatediff-lightning.mp4
```

VBench uses the same 15 prompts and seeds as A100 and reports the mean of 16
dimensions. The C500 acceptance run scored **0.705181**.
[VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animatediff_lightning_8step
```
