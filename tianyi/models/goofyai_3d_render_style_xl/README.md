# 3D Render Style XL

The A100 run applied 3D Render Style XL to SDXL Base 1.0 at the default LoRA scale. It used 512 × 512 output, FP16, Euler sampling, 50 steps, guidance 7.5 and a CPU noise generator. [Adapter](https://huggingface.co/goofyai/3d_render_style_xl/tree/5ec74a57db5e244a2157173781a7b29045f88237)

```sh
bash tianyi/models/goofyai_3d_render_style_xl/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/goofyai_3d_render_style_xl/bench.png
python3 evaluation/geneval/evaluate.py --model goofyai_3d_render_style_xl
```

GenEval accepted 76/80 single-object images and 10/20 two-object images. The category mean was **0.725**. [Evaluation](../../../evaluation/geneval)
