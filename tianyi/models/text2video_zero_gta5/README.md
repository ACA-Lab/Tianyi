# Text2Video-Zero GTA5

Generate four 256 × 256 frames at 4 fps with the model's DreamBooth style weights. The archived text-only run used the SD text encoder, UNet and VAE on one A100. It used PNDM, 50 steps, CFG 7.5 and motion strengths (12.0, 12.0). [Model and task](https://huggingface.co/PAIR/text2video-zero-controlnet-canny-gta5/tree/b999ecc5368f96d57e8b612b8cde0b50673e306d)

```bash
bash tianyi/models/text2video_zero_gta5/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/text2video_zero_gta5/sample.mp4
```

All 15 frozen clips decoded. Their VBench macro mean across 16 dimensions was **0.416406**. The benchmark used text prompts without Canny inputs. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model text2video_zero_gta5
```
