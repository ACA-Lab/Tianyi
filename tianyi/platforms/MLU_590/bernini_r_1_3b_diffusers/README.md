# Bernini-R 1.3B Diffusers

Bernini-R generates a video from a text prompt. The launcher uses the
author’s T2V renderer, with 40 UniPC steps, 81 frames at 848 × 480, and
16 fps. It downloads the pinned Diffusers weights to the Hugging Face
cache. [Model weights](https://huggingface.co/ByteDance/Bernini-R-1.3B-Diffusers/tree/ff4c5d4d2d31365c2ffeb30e9753065ee18f58ce)
· [Author code](https://github.com/bytedance/Bernini/tree/e6c2cf11843470b08491745947abcba9c3c6b079)

```sh
bash tianyi/platforms/MLU_590/bernini_r_1_3b_diffusers/run.sh \
    --prompt "A person swimming in the ocean" --seed 42 --output /outputs/bernini.mp4
```

The evaluator generates one clip for each of the 15 frozen prompts with
seeds 42–56 and scores all 16 VBench T2V dimensions.
[VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model bernini_r_1_3b_diffusers
```
