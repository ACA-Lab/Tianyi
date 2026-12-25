# DeciDiffusion v2.0 on MLU590

[DeciDiffusion v2.0](https://huggingface.co/Deci/DeciDiffusion-v2-0/tree/82c0da63edee713406247ce4dcdc847ac618fbd5) generates 512 × 512 images from text. Its
Squeezed DPM scheduler reduces a 16-step schedule to 10 denoising calls.
The model runs in FP16 with guidance 7.5 and guidance rescale 0.8.
The MLU rounds each UNet convolution to FP16 before adding its channel bias.

## Inference

Run from the repository root. The first call downloads the author's
pipeline and trained FlexibleUNet from Hugging Face. The shared image
includes Diffusers 0.21.4 for this model.

```bash
bash tianyi/platforms/MLU_590/deci_diffusion_v2/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/deci_diffusion_v2/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval) uses the first 100 prompts with seeds
42–141. Both platforms draw initial noise on the CPU and keep the black
images returned by the model's safety checker.
The detector allows TF32 for convolutions only, matching the A100 scorer.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model deci_diffusion_v2
```
