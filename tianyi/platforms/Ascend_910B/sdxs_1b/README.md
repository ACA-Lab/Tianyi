# SDXS 1B on Ascend 910B

[SDXS 1B](https://huggingface.co/AiArtLab/sdxs-1b) uses the pinned pipeline from Hugging Face and 40 flow matching steps at 1024 × 1408.

```bash
bash tianyi/platforms/Ascend_910B/sdxs_1b/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxs_1b/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model sdxs_1b
```
