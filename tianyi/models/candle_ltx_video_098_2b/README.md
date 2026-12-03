# LTX-Video 0.9.8 2B Distilled (Candle)

The Rust implementation runs the unified 2B diffusion checkpoint on CUDA and the GGUF T5 Q5_K_M encoder on CPU. The launcher encodes the original RGB frame sequence as lossless H.264. [Published weights](https://huggingface.co/oxide-lab/LTX-Video-0.9.8-2B-distilled/tree/97a56ae43148edc6a4d26efc9e35811458ad9a24) · [Candle sampler](https://github.com/FerrisMind/candle-video/tree/ebe43c414d2519535357113cad22d15fba0ce900)

```sh
bash tianyi/models/candle_ltx_video_098_2b/run.sh --prompt 'A cat playing with a ball of yarn' --seed 42 --output /outputs/candle_ltx_video_098_2b/sample.mp4
```

Run `M001514-t2v-08` used one A100 with seeds 42–56. All 15 clips decoded at 768 × 512, 97 frames and 25 fps. The 16-dimension VBench mean was **0.717226**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model candle_ltx_video_098_2b
```
