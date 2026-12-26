# MKLAN XXX NSFW Pony on MetaX C500

MKLAN XXX NSFW Pony is an SDXL text-to-image checkpoint based on Pony.
C500 uses the same FP16 weights and inference code as A100. GenEval uses
512 × 512 output, 50 Euler steps, guidance 7.5 and a CPU generator.
[Published checkpoint](https://huggingface.co/stablediffusionapi/mklan-xxx-nsfw-pony/tree/ab867c7f18d7423e25b93253312dd7e701857291)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/mklan_xxx_nsfw_pony/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/mklan_xxx_nsfw_pony/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.85**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mklan_xxx_nsfw_pony
```
