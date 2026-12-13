# Protogen x5.3 on MLU590

[Protogen x5.3](../../../models/protogen_x5_3/README.md) generates images from text. The MLU590 launcher loads the same FP16 checkpoint and VAE as A100. Both use 25 DPM-Solver++ steps, guidance 7.5 and the negative prompt `nude, naked`. A CPU generator supplies the initial noise. The text encoder, UNet and VAE run on MLU590.

Generate a 512 × 512 image in the [shared MLU590 environment](../../../../dockerfiles/Dockerfile_MLU590).

```sh
bash tianyi/platforms/MLU_590/protogen_x5_3/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md) with seeds 42 through 141. The evaluator averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model protogen_x5_3
```
