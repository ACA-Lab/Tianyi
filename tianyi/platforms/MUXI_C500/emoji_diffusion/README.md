# Emoji Diffusion on MetaX C500

Emoji Diffusion is a Stable Diffusion model that turns text prompts into
emoji-style illustrations. The launcher downloads the published model and
uses its PNDM scheduler, FP16 weights, 50 steps and guidance scale 7.5.
CLIP runs causal attention on C500.
[Published model](https://huggingface.co/valhalla/emoji-diffusion/tree/590d926ba61e02781bfd4935112015d4432f501d)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node.

```sh
bash tianyi/platforms/MUXI_C500/emoji_diffusion/run.sh \
  --prompt 'a smiling avocado emoji' --seed 42 --output /outputs/avocado.png
```

Run the same 100 GenEval prompts and CPU seeds as A100. C500 scored
**0.650** and A100 scored **0.675**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model emoji_diffusion
```
