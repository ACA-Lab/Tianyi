# Text2Video-Zero Arcane on Ascend 910B

The runner downloads [PAIR’s Arcane weights](https://huggingface.co/PAIR/text2video-zero-controlnet-canny-arcane) and generates four 512×512 frames at 4 fps. The text-only pipeline runs 50 PNDM steps with guidance 7.5.

```sh
tianyi/platforms/Ascend_910B/text2video_zero_arcane/run.sh --prompt "a person swimming in ocean" --seed 42 --output /outputs/arcane.mp4
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model text2video_zero_arcane
```

On the 15 [VBench](https://github.com/Vchitect/VBench) prompts, the mean across 16 dimensions was **0.710765** (A100 **0.732785**).
