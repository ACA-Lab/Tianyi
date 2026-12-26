# HunyuanVideo 1.5 480p T2V

Tencent's HunyuanVideo 1.5 generates video from a text prompt. The C500 launcher uses the same unquantized 480p checkpoint and author sampler as A100. It generates 49 frames at 848 × 480 and 24 fps with BF16, 50 sampling steps, guidance 6.0 and shift 5.0. [Author source](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5/tree/60783e704160023913bee78f0b47036d393d4dfa) · [Weights](https://huggingface.co/tencent/HunyuanVideo-1.5/tree/9b49404b3f5df2a8f0b31df27a0c7ab872e7b038)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node. The launcher downloads the model, text encoders and vision encoder from Hugging Face and ModelScope on first use.

```sh
bash tianyi/platforms/MUXI_C500/hunyuan_video15_480p_t2v/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

Run inference on all 15 VBench prompts and score the clips across 16 dimensions with the separate evaluator. The archived C500 run scored 0.766125 and the A100 run scored 0.767463. [Evaluation inputs and outputs](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model hunyuan_video15_480p_t2v
```
