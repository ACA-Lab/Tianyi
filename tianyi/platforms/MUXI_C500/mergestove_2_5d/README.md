# MergeStove 2.5D on MetaX C500

MergeStove 2.5D is a Stable Diffusion checkpoint for text-to-image
generation. Both platforms use the same FP16 weights at 512 × 512,
50 Euler Ancestral steps, and guidance 7.5.
[Published checkpoint](https://huggingface.co/LieDeath/MergeStove2.5D/tree/d99c2c327b384ef1f3a7e28d6428a55d986d0d53)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

## Inference

```sh
bash tianyi/platforms/MUXI_C500/mergestove_2_5d/run.sh \
  --prompt 'an illustration of a bookshop in the rain' --seed 42 \
  --output /outputs/mergestove_2_5d/bookshop.png
```

## Evaluation

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.72500** and A100 scored **0.73125**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mergestove_2_5d
```
