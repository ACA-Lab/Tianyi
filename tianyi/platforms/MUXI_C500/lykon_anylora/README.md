# Lykon AnyLoRA on MetaX C500

AnyLoRA is a Stable Diffusion checkpoint for generating images from text. The
C500 runner uses the [full Diffusers checkpoint](https://huggingface.co/Lykon/AnyLoRA/tree/5dac4354b7f5d32f140e1f0fbc849e92b744f347)
and shares the A100 settings. It uses PNDM with 50 steps, guidance 7.5, 512 × 512
images, FP16 denoising, and FP32 VAE decoding.

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render
node. Run these commands from the repository root.

```bash
bash tianyi/platforms/MUXI_C500/lykon_anylora/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/lykon_anylora/bench.png
python3 -m evaluation.geneval.evaluate_MUXIC500 --model lykon_anylora
```

The [GenEval evaluation](../../../../evaluation/geneval/README.md) generates
100 images with seeds 42–141 and scores object presence and count.
