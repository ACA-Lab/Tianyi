# Text2Video-Zero Avatar

Generate four 512 × 512 frames at 4 fps with the model's DreamBooth style weights. The archived text-only run used the SD text encoder, UNet and VAE on one A100. It used PNDM, 50 steps, CFG 7.5 and motion strengths (1.0, 0.0). [Model and task](https://huggingface.co/PAIR/text2video-zero-controlnet-canny-avatar/tree/4821e46548785b23b888b75154256876a7983a21)

```bash
bash tianyi/models/text2video_zero_avatar/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/text2video_zero_avatar/sample.mp4
```

All 15 frozen clips decoded. Their VBench macro mean across 16 dimensions was **0.716808**. The benchmark used text prompts without Canny inputs. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model text2video_zero_avatar
```
