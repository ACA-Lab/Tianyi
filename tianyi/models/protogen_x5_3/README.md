# Protogen x5.3

[Protogen x5.3](https://huggingface.co/darkstorm2150/Protogen_x5.3_Official_Release/blob/9c70c6edf4ed07460b9d6859d42340c3b9c22a83/README.md) is a Stable Diffusion 1.5 model for text-to-image generation. The launcher downloads the published Diffusers checkpoint and uses its bundled VAE. It follows the author's 25-step DPM-Solver++ example and uses the recommended negative prompt `nude, naked`.

Generate a 512 × 512 image on A100 with [guidance 7.5](config.json).

```sh
bash tianyi/models/protogen_x5_3/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Run the first 100 [GenEval prompts](../../../evaluation/geneval/README.md) with seeds 42 through 141. The score averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate.py --model protogen_x5_3
```
