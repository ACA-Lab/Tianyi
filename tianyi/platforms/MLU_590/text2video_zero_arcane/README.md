# Text2Video-Zero Arcane on MLU590

Text2Video-Zero uses an Arcane DreamBooth checkpoint to animate a text prompt. The runner downloads the pinned checkpoint from Hugging Face and runs the FP16 pipeline on one MLU590. Motion warping uses nearest-neighbor reflection with the original grid coordinates. [Checkpoint](https://huggingface.co/PAIR/text2video-zero-controlnet-canny-arcane)

```sh
bash tianyi/platforms/MLU_590/text2video_zero_arcane/run.sh \
    --prompt 'a person swimming in the ocean' --seed 42 --output /outputs/arcane.mp4
```

The evaluation uses 15 prompts. Each clip has four 512 × 512 frames at 4 fps, with 50 denoising steps and guidance 7.5. Archived VBench scores were **0.704721** on MLU590 and **0.732785** on A100. [VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model text2video_zero_arcane
```
