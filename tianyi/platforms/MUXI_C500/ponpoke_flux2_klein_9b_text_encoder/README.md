# Ponpoke FLUX.2-klein-9B Text Encoder on MetaX C500

This checkpoint replaces the text encoder and tokenizer in FLUX.2-klein-9B
with Ponpoke's BF16 Qwen3 model. Both platforms retain the BF16 denoiser and
VAE and use sequential CPU offloading. Inference produces 1024 × 1024 images
in four steps with guidance 1 and a device-local seed.
[Text encoder weights](https://huggingface.co/ponpoke/flux2-klein-9b-uncensored-text-encoder/tree/fba36e796aac081246708dd30392a401ba44922e) ·
[Klein base weights](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-9B/files?Revision=429fffab3014811a56c21359f408a155e0bda9e1)

Accept the text encoder's terms on Hugging Face and provide `HF_TOKEN`
for its first download. Run from the repository root with the shared C500
image.

```sh
bash tianyi/platforms/MUXI_C500/ponpoke_flux2_klein_9b_text_encoder/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/ponpoke-klein.png
```

The evaluator uses the same 100 GenEval prompts and seeds on both platforms.
Mean category accuracy was 0.96875 on A100 and 0.975 on C500.
[GenEval dataset and setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ponpoke_flux2_klein_9b_text_encoder
```
