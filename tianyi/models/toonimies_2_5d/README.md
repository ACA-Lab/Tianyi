# 2.5D Toonimies

The A100 evaluation used `multi/2.5D Toonimies.safetensors` with its embedded CLIP encoder, UNet and VAE, along with the SD1.5 Diffusers configuration from ModelScope. It generated 512 × 512 images with 50 PNDM steps and guidance scale 7.5. The pipeline ran in FP16 with FP32 VAE decoding and a seeded CPU generator. [Original checkpoint](https://huggingface.co/Konichan/Archive-Models/tree/92508b35a49ad8c8e10f4d6ab192fab01a5db320) · [ModelScope configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/tree/dc983240dd78d8251f6bbad75fd837e54006b3cc) · [Generation settings](config.json)

```bash
bash tianyi/models/toonimies_2_5d/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/toonimies_2_5d/bench.png
```

Run the full 100-prompt GenEval protocol from the repository root. The archived score was **0.6**, with 64 of 80 single-object prompts and 8 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model toonimies_2_5d
```
