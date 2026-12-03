# fofr SDXL Emoji

The A100 run applied fofr SDXL Emoji to SDXL Base 1.0 at the default LoRA scale. It used 512 × 512 output, FP16, Euler sampling, 50 steps, guidance 7.5 and a CPU noise generator. [Adapter](https://huggingface.co/fofr/sdxl-emoji/tree/d9adbc1e6d65aa36c5571da9340c53730a4f4eff)

```sh
bash tianyi/models/fofr_sdxl_emoji/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/fofr_sdxl_emoji/bench.png
python3 evaluation/geneval/evaluate.py --model fofr_sdxl_emoji
```

GenEval accepted 54/80 single-object images and 7/20 two-object images. The category mean was **0.5125**. The checkpoint is byte-identical to the SvenN SDXL Emoji release. Their 100 archived image hashes also match. [Evaluation](../../../evaluation/geneval)
