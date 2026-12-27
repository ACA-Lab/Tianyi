# F-Lite on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/Freepik/F-Lite) and [A100 settings](../../../models/f_lite/config.json).

```bash
bash tianyi/platforms/Ascend_910B/f_lite/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/f_lite/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model f_lite
```
