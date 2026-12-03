# SvenN SDXL Emoji

The A100 run applied SvenN SDXL Emoji to SDXL Base 1.0 at the default LoRA scale. It used 512 × 512 output, FP16, Euler sampling, 50 steps, guidance 7.5 and a CPU noise generator. [Adapter](https://huggingface.co/SvenN/sdxl-emoji/tree/e9181e87e94a02978490cb3975b1549b0e33559f)

```sh
bash tianyi/models/svenn_sdxl_emoji/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/svenn_sdxl_emoji/bench.png
python3 evaluation/geneval/evaluate.py --model svenn_sdxl_emoji
```

GenEval accepted 54/80 single-object images and 7/20 two-object images. The category mean was **0.5125**. This checkpoint has the same weights as fofr/SDXL Emoji. Their 100 archived image hashes also match. [Evaluation](../../../evaluation/geneval)
