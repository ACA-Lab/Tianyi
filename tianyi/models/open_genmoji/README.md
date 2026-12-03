# Open Genmoji

The [diverse-emoji LoRA](https://huggingface.co/EvanZhouDev/open-genmoji) runs on FLUX.1-dev in BF16 with model CPU offload. The launcher downloads the base and adapter automatically.

```bash
bash tianyi/models/open_genmoji/run.sh --prompt "emoji of a fox holding a sunflower" --output /outputs/fox.png
python3 -m evaluation.geneval.evaluate --model open_genmoji
```

The archived [GenEval100](../../../evaluation/geneval/) run used the original benchmark prompts at 512×512, 20 steps, and guidance 3.5. The detector marked 77/80 single-object images and 18/20 two-object images correct. Mean category accuracy was **0.93125**.
