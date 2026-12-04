# Foto Assisted Diffusion v0

The archived A100 run used the merged SD 1.5 checkpoint at 512 × 512, with 50 DDIM steps, CFG 7.5, and an FP16 VAE. [Checkpoint](https://huggingface.co/Dunkindont/Foto-Assisted-Diffusion-FAD_V0/tree/5755e84f7c840f353e573d6bb3bcfd0d90edffee)

```bash
bash tianyi/models/foto_assisted_diffusion_v0/run.sh --prompt 'a photo of a bench' --output /outputs/foto_assisted_diffusion_v0.png
python3 evaluation/geneval/evaluate.py --model foto_assisted_diffusion_v0
```

The archived GenEval100 score is **0.65**, the macro mean of the single-object and two-object categories in the first 100 prompts.
