# SomethingV2 on MLU590

SomethingV2 is a Stable Diffusion 1.5 checkpoint. The MLU590 entry uses the published Diffusers weights with an FP16 UNet and text encoder and FP32 VAE decoding. It shares the A100 settings of 512 × 512, 50 DDIM steps, guidance 7.5, an empty negative prompt and CPU seeds. [Model release](https://huggingface.co/NoCrypt/SomethingV2/tree/18bdd0f8bea13cc78d20d605ec423291057f1c1e)

## Inference

```sh
tianyi/platforms/MLU_590/something_v2/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model something_v2
```
