# Dark Victorian Artstyle on MetaX C500

Dark Victorian Artstyle is a Stable Diffusion checkpoint for gothic illustrations. Both platforms use the same published FP16 components.
The shared pipeline uses 512 × 512 images, 50 PNDM steps, guidance 7.5 and a CPU random generator.
[Published checkpoint](https://huggingface.co/proxima/darkvictorian_artstyle/tree/fd76bfd89bf0d063915f7d12548376139570bff2)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/dark_victorian_artstyle/run.sh \
  --prompt 'a gothic illustration of a Victorian street at dusk' --seed 42 \
  --output /outputs/dark_victorian_artstyle/street.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.6375**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dark_victorian_artstyle
```
