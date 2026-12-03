# KappaNeuro Studio Ghibli Style

The A100 run applied KappaNeuro Studio Ghibli Style to SDXL Base 1.0 at the default LoRA scale. It used 512 × 512 output, FP16, Euler sampling, 50 steps, guidance 7.5 and a CPU noise generator. [Adapter](https://huggingface.co/KappaNeuro/studio-ghibli-style/tree/da9711562e9090a3d5cacc0b5c874b81a11f80f3)

```sh
bash tianyi/models/kappaneuro_studio_ghibli_style/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/kappaneuro_studio_ghibli_style/bench.png
python3 evaluation/geneval/evaluate.py --model kappaneuro_studio_ghibli_style
```

GenEval accepted 59/80 single-object images and 8/20 two-object images. The category mean was **0.56875**. [Evaluation](../../../evaluation/geneval)
