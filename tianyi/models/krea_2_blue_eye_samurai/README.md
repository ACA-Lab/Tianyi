# Krea 2 Premium LoRAs · Blue Eye Samurai

This run used the Blue Eye Samurai style adapter from DeverStyle’s collection with Krea 2 Turbo and the Ostris pipeline. Generation prepends `dvr_bes_style, ` to each prompt and uses 512 × 512 pixels, BF16, eight steps, guidance 0 and model CPU offloading on one A100. Accept the Turbo terms and provide `HF_TOKEN` for access to the base. [Style collection](https://huggingface.co/DeverStyle/Krea-2-Premium-Loras/tree/2fff8f05a24e745a61d42fae02ddb34b271de7b9) · [Pipeline](https://huggingface.co/ostris/Krea2OstrisEdit/tree/f7c8fb245171282be356f9fb00e9710dc1830042)

```sh
bash tianyi/models/krea_2_blue_eye_samurai/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/krea_2_blue_eye_samurai/bench.png
```

GenEval accepted 65/80 single-object and 14/20 two-object images, yielding **0.75625** for this adapter. The evaluator used the original 100 prompt records, with CPU seeds 42–141 for inference. [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model krea_2_blue_eye_samurai
```
