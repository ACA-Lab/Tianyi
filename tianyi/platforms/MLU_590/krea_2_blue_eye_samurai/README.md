# Krea 2 Blue Eye Samurai on MLU590

Blue Eye Samurai is a style adapter from DeverStyle’s Krea 2 Premium LoRAs. It runs on one MLU590 with the Krea 2 Turbo BF16 checkpoint and the Ostris pipeline. Inference prepends `dvr_bes_style, ` to prompts and uses 512 × 512 pixels, eight steps and guidance 0. [Style collection](https://huggingface.co/DeverStyle/Krea-2-Premium-Loras/tree/2fff8f05a24e745a61d42fae02ddb34b271de7b9) · [Base mirror](https://huggingface.co/pinecoresystems/Krea-2-Turbo/tree/96c087e6055513f778d2242ce6dbf97d6ac5dde2)

```sh
bash tianyi/platforms/MLU_590/krea_2_blue_eye_samurai/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/krea_2_blue_eye_samurai/bench.png
```

The shared GenEval protocol generates 100 images and scores them on CPU. Both platforms scored **0.75625**. [GenEval](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model krea_2_blue_eye_samurai
```
