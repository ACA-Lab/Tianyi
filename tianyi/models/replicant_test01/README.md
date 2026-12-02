# Replicant Test01

The archived A100 benchmark used `Replicant_test01.safetensors` with Stable Diffusion 2 component configs, FP16 denoising and FP32 VAE decoding. It generated 512 × 512 images with 50 PNDM steps, v-prediction, guidance scale 7.5 and a seeded CPU generator. [Model release](https://huggingface.co/gsdf/Replicant/tree/a493e7dad4f44017ed03d4d7741abbb7ddef48c3) · [Stable Diffusion 2 configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2/files?Revision=10c1b4bed6a95ccc82f3710e71e072b1bdf54643) · [Generation settings](config.json)

```bash
bash tianyi/models/replicant_test01/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/replicant_test01/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.00625**, with 1 of 80 single-object prompts and 0 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model replicant_test01
```
