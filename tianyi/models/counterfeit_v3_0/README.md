# Counterfeit v3.0

The A100 pipeline generates 512 × 512 images with 50 PNDM steps, guidance scale 7.5 and a seeded CPU generator. The UNet and text encoder run in FP16, with FP16 VAE decoding. [Checkpoint](https://huggingface.co/gsdf/Counterfeit-V3.0/tree/d8ce63b3eb8e9102e54b3fcc07f9cb7a28ef30fc) · [Pipeline configuration](<https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=dc983240dd78d8251f6bbad75fd837e54006b3cc>) · [Sampling settings](config.json)

```bash
bash tianyi/models/counterfeit_v3_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/counterfeit_v3_0.png
```

```bash
python3 evaluation/geneval/evaluate.py --model counterfeit_v3_0
```

With `Counterfeit-V3.0_fix_fp16.safetensors`, GenEval100 scored **0.675**
(76/80 single-object and 8/20 two-object prompts). The earlier **0.725** used
the original VAE.
