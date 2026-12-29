# Magic Wan Image V2 on Ascend 910B

The [FP8 checkpoint](https://huggingface.co/wikeeyang/Magic-Wan-Image-V2) generates a single 768 × 768 frame in 30 Euler steps. The first run also downloads [UMT5 and the Wan 2.1 VAE](https://huggingface.co/Comfy-Org/Wan-2.1).

```sh
bash tianyi/platforms/Ascend_910B/magic_wan_image_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate_ascend910b --model magic_wan_image_v2
```

On the first 100 [GenEval prompts](../../../../evaluation/geneval/), 910B scored **0.88125** and A100 scored **0.8875**.
