# MyneFactory MF-Base on MetaX C500

MF-Base is a Stable Diffusion model that generates images from text. Both C500
and A100 use the same FP16 checkpoint, 50 PNDM steps, guidance scale 7.5 and a
seeded CPU generator at 512 × 512. The launcher downloads the model on first
use. [Published weights](https://huggingface.co/MyneFactory/MF-Base/tree/7c28bf720344651fe19a51ead7aba87b1b31bfbb)

## Inference

Use the [shared C500 image](../whitebox_cartoonizer/README.md)
and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/mf_base/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/mf_base/bench.png
```

## Evaluation

GenEval uses the first 100 prompts and seeds 42–141 on both platforms.
The archived scores were **0.64375** on C500 and **0.675** on A100.
[GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mf_base
```
