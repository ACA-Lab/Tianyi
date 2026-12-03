# Leonardo AI Style Illustration

The A100 run applied Leonardo AI Style Illustration to SDXL Base 1.0 at the default LoRA scale. It used 512 × 512 output, FP16, Euler sampling, 50 steps, guidance 7.5 and a CPU noise generator. [Adapter](https://huggingface.co/goofyai/Leonardo_Ai_Style_Illustration/tree/685526be6948e03ccf2c74c18504db467e22c0c3)

```sh
bash tianyi/models/leonardo_ai_style_illustration/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/leonardo_ai_style_illustration/bench.png
python3 evaluation/geneval/evaluate.py --model leonardo_ai_style_illustration
```

GenEval accepted 67/80 single-object images and 4/20 two-object images. The category mean was **0.51875**. [Evaluation](../../../evaluation/geneval)
