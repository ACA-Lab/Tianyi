# SD WikiArt v2 on Ascend 910B

Generate a 512 × 512 image with [SD WikiArt v2](https://huggingface.co/valhalla/sd-wikiart-v2/tree/03ed7e307e3d6b3be59224992c4a6cec7aabecea). The runner downloads the checkpoint and uses the [A100 sampling settings](../../../models/sd_wikiart_v2/config.json).

```bash
bash tianyi/platforms/Ascend_910B/sd_wikiart_v2/run.sh --prompt 'a sailboat at dusk' --seed 42 --output /outputs/sd_wikiart_v2/sailboat.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model sd_wikiart_v2
```
