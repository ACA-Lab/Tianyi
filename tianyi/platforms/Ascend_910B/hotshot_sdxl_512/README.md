# Hotshot SDXL-512 on Ascend 910B

Generate a 512 × 512 image with [Hotshot SDXL-512](https://huggingface.co/hotshotco/SDXL-512) and 50 Euler ancestral steps in FP32.

```bash
bash tianyi/platforms/Ascend_910B/hotshot_sdxl_512/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hotshot_sdxl_512/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model hotshot_sdxl_512
```
