# BitDance-14B-16x

BitDance generates 1024 × 1024 images from text using its binary diffusion sampler.
The launcher downloads the pinned [14B-16x checkpoint](https://huggingface.co/shallowdream204/BitDance-14B-16x/tree/eb7ba3ca19756c55c2d4ad0054cd50ba8cfadb54).
The model runs in BF16 on one MLU590. GenEval uses the archived 50 sampling steps,
guidance 7.5 and the publisher’s sampler seeded on the accelerator.

```sh
bash tianyi/platforms/MLU_590/bitdance_14b_16x/run.sh --prompt "a photo of a bench" \
    --seed 42 --output /outputs/bench.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model bitdance_14b_16x
```
