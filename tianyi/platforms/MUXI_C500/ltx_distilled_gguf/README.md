# LTX 2.3 Distilled Q6_K on MetaX C500

LTX 2.3 Distilled generates video and synchronized audio from a text prompt. C500 uses the same Q6_K transformer, VAE and Gemma encoder as A100. The workflow uses eight Euler ancestral CFG++ steps with the preset sigma schedule and guidance 1. [Published weights](https://huggingface.co/Abiray/LTX-2.3-22B-DISTILLED-1.1-GGUF/tree/4210fd6e7f91c71b7e1eb9d4feba9e4fda240df4)

Set `MUXI_RENDER_DEVICE` and use the shared C500 image. The launcher downloads the weights and writes a 768 × 512 MP4 with 121 frames at 24 fps and stereo audio.

```sh
bash tianyi/platforms/MUXI_C500/ltx_distilled_gguf/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx-distilled.mp4
```

Evaluation uses the same 15 VBench prompts and seeds 42–56 as A100. With the same GPU evaluator applied to both sets of clips, C500 scored 0.666067 and A100 scored 0.644841 across 16 dimensions. [Dataset and evaluation](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx_distilled_gguf
```
