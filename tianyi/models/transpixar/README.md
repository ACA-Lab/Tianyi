# TransPixar

The archived run used one A100, BF16 and the author's CogVideoX-5B RGBA attention adapters. It generated 49 frames at 720 × 480 with 50 steps and dynamic CFG 6, then exported premultiplied RGB and alpha as separate 8 fps clips. The upstream Adobe Research License limits use to noncommercial research. [Author source and license](https://github.com/wileewang/TransPixeler/tree/a704f8037f5ceb93770eb432f9db847ad5a49c27) · [RGBA checkpoint](https://huggingface.co/wileewang/TransPixar/tree/34d2d93c68bf63698d1cfa751a45cbe0d213e144)

```bash
bash tianyi/models/transpixar/run.sh --prompt 'A translucent glass butterfly flaps its wings'
python3 evaluation/vbench_t2v/evaluate.py --model transpixar
```

The archived VBench score is **0.511262** on the RGB clips for the frozen 15 prompts. The alpha clips are retained in `native_alpha/`.
