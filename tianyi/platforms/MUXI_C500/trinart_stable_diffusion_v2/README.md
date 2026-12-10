# Trinart Stable Diffusion v2 on MetaX C500

Trinart Stable Diffusion v2 generates anime-style images from text. It
uses the published FP16 pipeline and its PNDM scheduler at 512 × 512, with
50 steps and guidance scale 7.5.
[Published checkpoint](https://huggingface.co/naclbit/trinart_stable_diffusion_v2/tree/c32b10d4fab64b128794856d123675be761193b4)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/trinart_stable_diffusion_v2/run.sh \
  --prompt 'an anime illustration of a bench beneath cherry blossoms' --seed 42 \
  --output /outputs/trinart_stable_diffusion_v2/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.63125** and A100 scored **0.61250**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model trinart_stable_diffusion_v2
```
