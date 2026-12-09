# BitDance-14B-64x

BitDance is a text-to-image model that generates images with a binary diffusion sampler.
The launcher downloads the pinned [14B-64x weights](https://huggingface.co/shallowdream204/BitDance-14B-64x/tree/dd8b9f1b141a775e70f52011a87b2bcc1e32b75d).
It uses the shared MLU590 image and runs on one card in BF16 at 1024 × 1024
with 50 sampling steps and guidance 7.5. The generation modules move to CPU
during autoencoder decoding and return to the MLU before the next prompt.

```sh
bash tianyi/platforms/MLU_590/bitdance_14b_64x/run.sh --prompt 'a photo of a bench' \
    --seed 42 --output /outputs/bench.png
```

The first 100 GenEval prompts use seeds 42–141. The archived result was 0.975
on each platform, with 80/80 single-object and 19/20 two-object prompts passing.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model bitdance_14b_64x
```
