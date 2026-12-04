# Qualcomm Stable Diffusion 1.5 (CUDA)

M001624 indexes Qualcomm's device release. The archived A100 evaluation used the corresponding Stable Diffusion 1.5 Diffusers base from ModelScope, loaded in FP16. [Qualcomm release](https://huggingface.co/qualcomm/Stable-Diffusion-v1.5/tree/2145f25b95be7dea75da6a623e874266f5934395) · [CUDA weights](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files)

The run generated 512 × 512 images with 30 PNDM steps, guidance scale 7.5 and a CUDA generator. [Pinned revision and settings](config.json)

```bash
bash tianyi/models/qai_sd15_cuda/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sd15.png
python3 evaluation/geneval/evaluate.py --model qai_sd15_cuda
```

Run `M001624-t2i-02` scored **0.65** on all 100 prompts. [GenEval100 protocol](../../../evaluation/geneval/README.md)
