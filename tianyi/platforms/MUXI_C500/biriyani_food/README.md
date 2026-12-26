# Biriyani Food on MetaX C500

Biriyani Food is a Stable Diffusion checkpoint for generating images of biriyani. C500 shares the A100 pipeline and the same published FP16 components.
Both platforms use 512 × 512 images, 50 PNDM steps, guidance 7.5 and a CPU random generator.
[Published checkpoint](https://huggingface.co/ashiqabdulkhader/biriyani-food/tree/79319db1bbfed93b5c5f90dc4c2f245d46bfcdff)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/biriyani_food/run.sh \
  --prompt 'an image of biriyani' --seed 42 \
  --output /outputs/biriyani_food/sample.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.575**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model biriyani_food
```
