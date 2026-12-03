# LEGO Minifig XL

The A100 run applied LEGO Minifig XL to SDXL Base 1.0 at the default LoRA scale. It used 512 × 512 output, FP16, Euler sampling, 50 steps, guidance 7.5 and a CPU noise generator. [Adapter](https://huggingface.co/nerijs/lego-minifig-xl/tree/bcc956d2e32379f9990305bb6f3c4ac7e6de0916)

```sh
bash tianyi/models/lego_minifig_xl/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/lego_minifig_xl/bench.png
python3 evaluation/geneval/evaluate.py --model lego_minifig_xl
```

GenEval accepted 55/80 single-object images and 8/20 two-object images. The category mean was **0.54375**. [Evaluation](../../../evaluation/geneval)
