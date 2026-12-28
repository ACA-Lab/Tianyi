# Text2Video-Zero Avatar on Ascend 910B

The launcher downloads [Avatar](https://huggingface.co/PAIR/text2video-zero-controlnet-canny-avatar) and generates four 512 × 512 frames at 4 fps from a text prompt.

```bash
bash tianyi/platforms/Ascend_910B/text2video_zero_avatar/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/avatar.mp4
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model text2video_zero_avatar
```

[VBench](../../../../evaluation/vbench_t2v/) runs 15 prompts with 50 PNDM steps and guidance 7.5.
