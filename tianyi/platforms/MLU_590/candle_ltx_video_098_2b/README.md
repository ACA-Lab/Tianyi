# LTX-Video 0.9.8 2B Distilled (Candle)

[Candle](https://github.com/FerrisMind/candle-video/tree/ebe43c414d2519535357113cad22d15fba0ce900) runs the distilled video model and VAE in BF16 on one MLU590. The Q5_K_M text encoder runs on CPU. Seven denoising steps produce 97 frames at 768 × 512. FFmpeg writes a lossless RGB MP4 at 25 fps.

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/README.md). The first run downloads the [checkpoint, GGUF encoder and tokenizer](https://huggingface.co/oxide-lab/LTX-Video-0.9.8-2B-distilled/tree/97a56ae43148edc6a4d26efc9e35811458ad9a24) from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/candle_ltx_video_098_2b/run.sh \
  --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts and seeds 42–56. The mean across 16 dimensions was **0.685740** on MLU590 and **0.717226** on A100. Both runs use PCG32 for the initial latents and cuRAND XORWOW for VAE noise. The MLU run draws that noise on the host, so FP32 rounding can differ from CUDA.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model candle_ltx_video_098_2b
```
