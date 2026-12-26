# Diffusion Fashion on MetaX C500

Diffusion Fashion is a Stable Diffusion checkpoint fine-tuned for fashion images. C500 shares the A100 pipeline and the same published FP16 components.
Both platforms use 512 × 512 images, 50 PNDM steps, guidance 7.5 and a CPU random generator.
[Published checkpoint](https://huggingface.co/MohamedRashad/diffusion_fashion/tree/ec8815076d476ca606aa1b76219edeb02497d5b8)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/diffusion_fashion/run.sh \
  --prompt 'a fashion photograph of a wool coat' --seed 42 \
  --output /outputs/diffusion_fashion/coat.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.7** and A100 scored **0.675**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model diffusion_fashion
```
