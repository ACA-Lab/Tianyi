# Qwen Edit 2509 Photo to Anime

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_photo_to_anime
```

Each RGB fixture is resized to fit 512 × 512 with Lanczos while preserving its aspect ratio. The requested output is 512 × 512. The adapter weight is 1. The frozen Hugging Face file matches the scored ModelScope checkpoint by SHA-256. Sampling uses 20 steps and true CFG 4.

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded per fixture. The archived software versions were Diffusers 0.36.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e) · [LoRA revision](https://huggingface.co/autoweeb/Qwen-Image-Edit-2509-Photo-to-Anime/tree/2fdebf4e0c1ea04ef3037ff531bc5a4a3a842396)

Archived run `M000177-edit-144` generated and scored all 50 images. Its ImgEdit Judge mean was **3.49/5 (0.698)**. The 15 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
