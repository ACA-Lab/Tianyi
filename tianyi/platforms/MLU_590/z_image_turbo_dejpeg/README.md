# Z-Image-Turbo DeJPEG Detailed on MLU590

DeJPEG Detailed is a LoRA for Z-Image-Turbo. This entry uses the BF16 base model and the unfused LoRA at weight 1. Inference runs on one MLU590 with model CPU offload. The shared sampling configuration uses 512 × 512 pixels, eight FlowMatch Euler steps, guidance 0, and a CPU random generator. [Hugging Face](https://huggingface.co/wcde/Z-Image-Turbo-DeJPEG-Lora/tree/a963b554171a35895660af26fe9e931994fb9587) · [Configuration](../../../models/z_image_turbo_dejpeg/config.json)

```sh
bash tianyi/platforms/MLU_590/z_image_turbo_dejpeg/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/z_image_turbo_dejpeg/bench.png
```

GenEval uses the same 100 prompts and seeds as the A100 run. The detector scores the generated images on CPU. MLU590 scored **0.925** and A100 scored **0.950**.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model z_image_turbo_dejpeg
```
