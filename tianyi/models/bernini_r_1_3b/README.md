# Bernini-R 1.3B

The native Bernini-R guider runs the BF16 denoiser with a Q5_K_M UMT5 encoder and Wan 2.1 VAE. It samples 33 frames at 832 × 480 with 30 Euler steps and the simple schedule. ComfyUI saves animated WebP and the runner encodes the frames as H.264 at 16 fps. [Weights](https://huggingface.co/neuregex/Bernini-1.3B-ComfyUI/tree/a34c3f96f60566e47b8729712ac92a29f87955b1) · [Native guider](https://github.com/neuregex/ComfyUI-BerniniR/tree/1bd2745ad0a5bc0f1e3e17fe12f6dfcdb1a8366a)

```sh
bash tianyi/models/bernini_r_1_3b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/bernini_r_1_3b/sample.mp4
python3 evaluation/vbench_t2v/evaluate.py --model bernini_r_1_3b
```

Run `M001332-t2v-16` generated one video per prompt on a single A100. Across 15 prompts and 16 VBench dimensions, the mean score was **0.689251**. [Evaluation](../../../evaluation/vbench_t2v/README.md)
