# BK-SDM-Tiny on Ascend 910B

Generate a 512 × 512 image with [BK-SDM-Tiny](https://huggingface.co/nota-ai/bk-sdm-tiny) and 50 sampling steps.

```bash
bash tianyi/platforms/Ascend_910B/bk_sdm_tiny/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bk_sdm_tiny/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model bk_sdm_tiny
```
