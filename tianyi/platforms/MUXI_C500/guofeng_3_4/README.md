# GuoFeng 3.4 on MetaX C500

GuoFeng 3.4 generates Chinese historical-style characters and scenes.
Both platforms use the author's 1024 × 1024 DDIM settings with 50 steps
and guidance 5. The U-Net and text encoder use FP16, and the VAE decodes
in FP32.
[Published checkpoint](https://huggingface.co/xiaolxl/GuoFeng3/tree/9d5b9ff2e31660ec58bfb552468aca42faabe12d)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/guofeng_3_4/run.sh \
  --prompt 'an ink painting of a traveler in a mountain village' --seed 42 \
  --output /outputs/guofeng_3_4/traveler.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.65000** and A100 scored **0.64375**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model guofeng_3_4
```
