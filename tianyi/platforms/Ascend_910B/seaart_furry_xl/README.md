# SeaArt Furry XL on Ascend 910B

[SeaArt Furry XL](https://huggingface.co/SeaArtLab/SeaArt-Furry-XL-1.0/tree/e5fbede99f4a7cbd738d337ff9e6c8fa31278741) uses the FP16 checkpoint and decodes in FP32. The [A100 settings](../../../models/seaart_furry_xl/config.json) use 50 Euler steps at 512 × 512.

```bash
bash tianyi/platforms/Ascend_910B/seaart_furry_xl/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) scored **0.54375**.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model seaart_furry_xl
```
