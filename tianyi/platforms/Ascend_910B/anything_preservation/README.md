# Anything-Preservation on Ascend 910B

Generate a 512 × 640 image with the [Hugging Face checkpoint](https://huggingface.co/AdamOswald1/Anything-Preservation) and [A100 settings](../../../models/anything_preservation/config.json).

```bash
bash tianyi/platforms/Ascend_910B/anything_preservation/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/anything_preservation/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model anything_preservation
```
