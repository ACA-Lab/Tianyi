# FantasyMix on MetaX C500

FantasyMix is a Stable Diffusion checkpoint for fantasy illustrations.
C500 uses the same checkpoint and inference code as A100. Both platforms
generate 512 × 512 images in FP16 with 50 PNDM steps, guidance 7.5 and
CPU-seeded noise.
[FantasyMix weights](https://huggingface.co/theintuitiveye/FantasyMix/tree/d6b1f1670cd8d1bda00f0c4d4cabfa38bf9ae609)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/fantasy_mix/run.sh \
  --prompt 'a forest path leading to a stone tower' --seed 42 \
  --output /outputs/fantasy_mix/tower.png
```

Run the same 100 GenEval prompts and seeds as A100. Both platforms
scored **0.675**. [GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model fantasy_mix
```
