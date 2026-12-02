# Text2Video-Zero Anime

Generate four 256 × 256 frames at 4 fps with the model's DreamBooth style weights. The archived text-only run used the SD text encoder, UNet and VAE on one A100. It used PNDM, 50 steps, CFG 7.5 and motion strengths (12, 12). [Model and task](https://huggingface.co/PAIR/text2video-zero-controlnet-canny-anime/tree/a899ef66873284213cc9f5f2eac3602166490b2e)

```bash
bash tianyi/models/text2video_zero_anime/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/text2video_zero_anime/sample.mp4
```

All 15 frozen clips decoded. Their VBench macro mean across 16 dimensions was **0.605544**. The benchmark used text prompts without Canny inputs. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model text2video_zero_anime
```
