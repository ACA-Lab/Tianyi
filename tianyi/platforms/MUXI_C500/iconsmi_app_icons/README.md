# IconsMI App Icons on MetaX C500

IconsMI App Icons is a Stable Diffusion checkpoint for generating application icons. C500 shares the A100 pipeline and the same FP16 components.
Both platforms use 512 × 512 images, 50 PNDM steps, guidance 7.5 and a CPU random generator.
[Published checkpoint](https://huggingface.co/artificialguybr/IconsMI-AppIconsModelforSD/tree/9f968d4ef7d6d5615447b2815d5c8e3b516e4062)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/iconsmi_app_icons/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/iconsmi_app_icons/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.63125** and A100 scored **0.625**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model iconsmi_app_icons
```
