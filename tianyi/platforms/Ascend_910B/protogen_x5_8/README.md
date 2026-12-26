# Protogen x5.8 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/darkstorm2150/Protogen_x5.8_Official_Release) and [A100 settings](../../../models/protogen_x5_8/config.json).

```bash
bash tianyi/platforms/Ascend_910B/protogen_x5_8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/protogen_x5_8/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model protogen_x5_8
```
