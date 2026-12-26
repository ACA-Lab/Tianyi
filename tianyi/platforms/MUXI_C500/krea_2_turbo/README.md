# Krea 2 Turbo on MetaX C500

Krea 2 Turbo is the distilled Krea 2 model for text-to-image generation.
It uses the original Turbo weights, Qwen3-VL-4B-Instruct and the Qwen Image
VAE. Both platforms use BF16 for the denoiser and text encoder and FP32
for VAE decoding. The shared inference settings generate 1024 × 1024
images in eight FlowMatch Euler steps with guidance 0 and a CPU seed.
[Original Krea 2 Turbo weights](https://huggingface.co/krea/Krea-2-Turbo/tree/98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7)

Accept the publisher's terms on Hugging Face and provide `HF_TOKEN`
for the first download. Run from the repository root with the shared C500 image.

```sh
bash tianyi/platforms/MUXI_C500/krea_2_turbo/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/krea-turbo.png
```

The evaluator uses the frozen 100 GenEval prompts and seeds 42–141 on both
platforms. With FP32 VAE decoding, mean category accuracy was 0.96875
on A100 and 0.96250 on C500. [GenEval dataset and setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model krea_2_turbo
```
