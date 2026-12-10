# DreamShaper 7 on MetaX C500

DreamShaper 7 generates illustrations and photographs from text prompts.
Both platforms use the published FP16 checkpoint and bundled VAE with
512 × 512 output, 50 DEIS steps, guidance scale 7.5 and a seeded CPU generator.
[Published checkpoint](https://huggingface.co/Lykon/dreamshaper-7/tree/9b481047f77996efa025e75e03941dbf51f506ad)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/dreamshaper_7/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/dreamshaper_7/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.825**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dreamshaper_7
```
