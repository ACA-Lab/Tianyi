# Shakker AWPortrait-Z on Ascend 910B

[AWPortrait-Z](https://huggingface.co/Shakker-Labs/AWPortrait-Z/tree/9f264c4784cf3a9be4ba4769b9bb516d84905365) runs at scale 1 with [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo). It takes 9 steps at 512 × 512.

```bash
bash tianyi/platforms/Ascend_910B/shakker_awportrait_z/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) scored **0.91875**.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model shakker_awportrait_z
```
