# cogvideox-disney-adamw-4000-0.0003-constant

The A100 run used CogVideoX DDIM with dynamic CFG 6 and a device-local seeded generator. The adapter applies `BW_STYLE` to each prompt and loads the LoRA at strength 0.5. It generates 49 frames at 480 × 320 and 8 fps using 50 denoising steps. [Adapter weights](https://huggingface.co/a-r-r-o-w/cogvideox-disney-adamw-4000-0.0003-constant/tree/b8ac6757c3b6e19d13ea10fe9d825b921bdaafe5) · [Base model](https://huggingface.co/zai-org/CogVideoX-5b/tree/8fc5b281006c82b82d34fd2543d2f0ebb4e7e321)

Generate a video and run the 15-video VBench evaluation from the repository root.

```bash
bash tianyi/models/cogvideox_disney_4000/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/cogvideox_disney_4000/sample.mp4
python3 evaluation/vbench_t2v/evaluate.py --model cogvideox_disney_4000
```

The archived mean of the 16 official VBench dimensions is **0.612226**. [Sampling configuration](config.json)
