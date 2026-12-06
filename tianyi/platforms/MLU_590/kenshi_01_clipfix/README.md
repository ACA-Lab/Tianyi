# Kenshi 01 on MLU590

Kenshi 01 is a Stable Diffusion 1.5 merge for semi-realistic illustrations. The A100 and MLU590 GenEval launchers share `KENSHI01_Pruned.safetensors` and the same sampling settings. They use FP16 denoising, FP32 VAE decoding, 50 PNDM steps and guidance scale 7.5. [Shared settings](../../../models/kenshi_01_clipfix/config.json) · [Checkpoint](https://huggingface.co/SweetLuna/Kenshi/blob/df91362aaa3307adb89e4dec81e1f05cad5646eb/KENSHI%2001/KENSHI01_Pruned.safetensors)

## Inference

Run from the repository root with the shared MLU590 image. The launcher downloads the checkpoint and configuration from Hugging Face on first use.

```sh
bash tianyi/platforms/MLU_590/kenshi_01_clipfix/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/kenshi_01_clipfix/bench.png
```

## Evaluation

GenEval generates 100 images on MLU590 and scores them on CPU. The archived run scored **0.75**, with 76/80 single-object and 11/20 two-object prompts correct.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model kenshi_01_clipfix
```
