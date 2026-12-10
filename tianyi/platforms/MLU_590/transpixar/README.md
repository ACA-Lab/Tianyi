# TransPixar on MLU590

TransPixar adds RGBA attention adapters to CogVideoX-5B. It generates 49 frames at 720 × 480 with 50 DPM steps, dynamic CFG 6 and an 8 fps export. The command writes premultiplied RGB to the output path and a separate alpha clip under `native_alpha/`. Model weights move from host memory to one MLU590 as each layer runs. The first run downloads the base model and RGBA weights from Hugging Face. The author’s license limits use to noncommercial research. [Author code and license](https://github.com/wileewang/TransPixeler/tree/a704f8037f5ceb93770eb432f9db847ad5a49c27) · [Weights and settings](../../../models/transpixar/config.json)

```bash
bash tianyi/platforms/MLU_590/transpixar/run.sh --prompt 'A translucent glass butterfly flaps its wings' --seed 42 --output /outputs/transpixar.mp4
```

VBench scores the RGB clips from the shared 15 prompts on CPU. The archived mean was **0.522525** on MLU590 and **0.511262** on A100. [Evaluation protocol](../../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model transpixar
```
