# 2.5D Toonimies on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/Konichan/Archive-Models) and [A100 settings](../../../models/toonimies_2_5d/config.json).

```bash
bash tianyi/platforms/Ascend_910B/toonimies_2_5d/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/toonimies_2_5d/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model toonimies_2_5d
```
