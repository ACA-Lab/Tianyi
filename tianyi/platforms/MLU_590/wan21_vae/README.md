# Wan 2.1 video VAE on MLU590

The [Wan 2.1 VAE](https://huggingface.co/wangkanai/wan21-vae/tree/c8df74e1c6566116f0c060a2d0136847ccc49b6f) encodes and reconstructs nine video frames at 256 × 256. It runs in FP32 with PyTorch attention on MLU590.

```sh
bash tianyi/platforms/MLU_590/wan21_vae/run.sh --input /outputs/input.mp4 --output /outputs/reconstructed.mp4
```

```sh
python3 evaluation/davis_video_vae/evaluate_MLU590.py --model wan21_vae
```

The benchmark uses 15 DAVIS 2017 validation clips. It computes RGB PSNR on the reconstructed frames before writing the video previews. [Dataset and scoring](../../../../evaluation/davis_video_vae/README.md)
