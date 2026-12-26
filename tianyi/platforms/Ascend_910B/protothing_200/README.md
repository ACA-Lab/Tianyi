# ProtoThing 200 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/NiteStormz/ProtoThing_200) and [A100 settings](../../../models/protothing_200/config.json).

```bash
bash tianyi/platforms/Ascend_910B/protothing_200/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/protothing_200/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model protothing_200
```
