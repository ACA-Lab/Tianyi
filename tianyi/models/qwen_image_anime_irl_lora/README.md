# Qwen-Image Anime IRL LoRA

Generate 512 × 512 images with the Anime IRL LoRA at scale 1. The A100 run used 50 steps, true CFG 4, a literal single-space negative prompt, a 512-token limit and a CPU generator. It kept the BF16 transformer blocks on two GPUs, the text encoder on the second and the VAE on the first. [Adapter](https://huggingface.co/flymy-ai/qwen-image-anime-irl-lora/tree/8dcca17f33d54db932aa7f11ab944b500304ce07) · [Qwen-Image base](https://modelscope.cn/models/Qwen/Qwen-Image/files?Revision=ea93a4238ec8a7781b856025dacd50d18ef51972)

```sh
bash tianyi/models/qwen_image_anime_irl_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/qwen_image_anime_irl_lora/bench.png
```

The benchmark used the frozen captions verbatim with the adapter active. GenEval accepted 80/80 single-object images and 19/20 two-object images. Mean category accuracy was **0.975**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model qwen_image_anime_irl_lora
```
