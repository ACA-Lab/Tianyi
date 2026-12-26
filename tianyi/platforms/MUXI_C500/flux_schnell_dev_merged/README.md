# FLUX.1 Schnell–Dev Merged on MetaX C500

This checkpoint combines the FLUX.1 Schnell and Dev transformers. C500 loads the author's single-file transformer and the same FLUX.1-dev encoders and VAE as A100.
Both platforms use FP16 inference, FP32 VAE decoding, 1024 × 1024 images, 8 FlowMatch Euler steps, guidance 3.5 and a CPU random generator.
[Published merged transformer](https://huggingface.co/drbaph/FLUX.1-schnell-dev-merged/tree/10a47dc71831f3583e663f9c160713445347012e) · [FLUX.1-dev encoders and VAE](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/flux_schnell_dev_merged/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/flux_schnell_dev_merged/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.95**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_schnell_dev_merged
```
