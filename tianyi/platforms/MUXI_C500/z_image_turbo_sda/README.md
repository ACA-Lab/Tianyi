# Z-Image-Turbo SDA on MetaX C500

Z-Image-Turbo SDA is a full-factor LoKr adapter for Z-Image-Turbo.
Both platforms merge the same adapter into the BF16 transformer.
GenEval uses 512 × 512 output, eight FlowMatch Euler steps, guidance 0
and a CPU generator.
[Published checkpoint](https://huggingface.co/F16/z-image-turbo-sda/tree/41a61f7c06155a681a04a1c8f775243393ed64d8)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/z_image_turbo_sda/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/z_image_turbo_sda/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.85**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_image_turbo_sda
```
