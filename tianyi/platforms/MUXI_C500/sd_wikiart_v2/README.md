# SD WikiArt v2 on MetaX C500

SD WikiArt v2 is a Stable Diffusion checkpoint for generating artwork from text.
The C500 launcher shares the A100 inference code. Both platforms use
FP16, 512 × 512 output, 50 PNDM steps, guidance 7.5 and CPU-seeded noise.
[Published checkpoint](https://huggingface.co/valhalla/sd-wikiart-v2/tree/03ed7e307e3d6b3be59224992c4a6cec7aabecea)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/sd_wikiart_v2/run.sh \
  --prompt 'an oil painting of a fishing boat at dawn' --seed 42 \
  --output /outputs/sd_wikiart_v2/boat.png
```

Evaluate the same 100 prompts and seeds as A100. With the same GenEval
scorer, C500 scored **0.65625** and A100 scored **0.63125**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd_wikiart_v2
```
