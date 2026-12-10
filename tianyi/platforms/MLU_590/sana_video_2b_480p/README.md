# SANA-Video 2B 480p on MLU590

SANA-Video 2B generates video from text. This runner downloads the pinned Diffusers checkpoint from Hugging Face. The BF16 transformer and Gemma 2 encoder run on one MLU590 with the FP32 Wan VAE and tiled decoding. The default run produces 81 frames at 832 × 480 and 16 fps using 50 steps and guidance 6. [Checkpoint](https://huggingface.co/Efficient-Large-Model/SANA-Video_2B_480p_diffusers/tree/db5f398b13ca086d09a50ce156c20527773841b1)

```sh
bash tianyi/platforms/MLU_590/sana_video_2b_480p/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 \
    --output /outputs/sana_video_2b_480p/sample.mp4
```

The evaluation uses the same 15 prompts, seeds, and 16 VBench dimensions on both platforms. The archived scores were **0.757580** on MLU590 and **0.755926** on A100. [VBench evaluation](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model sana_video_2b_480p
```
