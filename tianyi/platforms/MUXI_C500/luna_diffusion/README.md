# Luna Diffusion on MetaX C500

Luna Diffusion generates stylized illustrations from text. Both platforms load the same published FP16 Stable Diffusion components.
The shared pipeline uses 512 × 512 images, 50 DDIM steps, guidance 7.5 and a CPU random generator.
[Published checkpoint](https://huggingface.co/proximasanfinetuning/luna-diffusion/tree/b119f82f9979a0c3a8310983c3b8991ecd184fb5)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/luna_diffusion/run.sh \
  --prompt 'an illustration of a moonlit garden and a stone fountain' --seed 42 \
  --output /outputs/luna_diffusion/garden.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.66875**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model luna_diffusion
```
