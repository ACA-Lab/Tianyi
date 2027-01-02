# FLUX Yarn Art LoRA on MetaX C500

Yarn Art adds a knitted texture to images generated with FLUX.1-dev.
The launcher uses BF16, 512 × 512 pixels, 20 steps and guidance 3.5.
Accept the FLUX.1-dev license on Hugging Face and set `HF_TOKEN` before
downloading the base model for the first time.
[FLUX.1-dev base](https://huggingface.co/black-forest-labs/FLUX.1-dev)
[Published checkpoint](https://huggingface.co/linoyts/yarn_art_Flux_LoRA/tree/fe3f1bf5585105f4942c822799848b20a0b0cf04)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use. It encodes
the prompts with BF16 T5 on CPU and runs the denoiser and VAE on C500.

```sh
bash tianyi/platforms/MUXI_C500/flux_yarn_art/run.sh \
  --prompt 'a knitted yarn sculpture of an orange cat' --seed 42 \
  --output /outputs/flux_yarn_art/cat.png
```

Run the same 100 GenEval prompts and seeds as A100.
The CPU evaluator reported **0.86250** and **0.86875** on the two C500
hosts, compared with **0.89375** on A100.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_yarn_art
```
