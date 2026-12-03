# Mickey 1928

The A100 run applied Mickey 1928 to SDXL Base 1.0 at the default LoRA scale. It used 512 × 512 output, FP16, Euler sampling, 50 steps, guidance 7.5 and a CPU noise generator. [Adapter](https://huggingface.co/Pclanglais/Mickey-1928/tree/e4700b8de64b68371bf3f6b2cf408ddcd32d8d01)

```sh
bash tianyi/models/mickey_1928/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/mickey_1928/bench.png
python3 evaluation/geneval/evaluate.py --model mickey_1928
```

GenEval accepted 42/80 single-object images and 3/20 two-object images. The category mean was **0.3375**. [Evaluation](../../../evaluation/geneval)
