# AnyLoRA on MLU590

[AnyLoRA](https://huggingface.co/Lykon/AnyLoRA/tree/5dac4354b7f5d32f140e1f0fbc849e92b744f347) is a full Stable Diffusion 1.5 checkpoint that also serves as a base for training LoRAs. The launcher downloads the pinned Diffusers files from Hugging Face.

## Inference

Use the checkpoint on its own. The pipeline runs 50 PNDM steps with guidance 7.5 at 512 × 512, then decodes the FP16 latent with the VAE in FP32.

```bash
bash tianyi/platforms/MLU_590/lykon_anylora/run.sh \
    --prompt 'a watercolor of a mountain village' --seed 42 --output /outputs/lykon_anylora/sample.png
```

## GenEval

The [100-prompt run](../../../../evaluation/geneval/README.md) uses seeds 42–141. On MLU590, 77 of 80 single-object images and 9 of 20 two-object images passed. The mean category accuracy was **0.70625** on MLU590 and **0.71250** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model lykon_anylora
```
