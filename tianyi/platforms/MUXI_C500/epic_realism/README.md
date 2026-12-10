# epiCRealism on MetaX C500

epiCRealism generates photorealistic images from text. The shared inference
settings use FP16, 512 × 512 images, 50 DDIM steps and guidance scale 7.5.
[Published checkpoint](https://huggingface.co/emilianJR/epiCRealism/tree/6522cf856b8c8e14638a0aaa7bd89b1b098aed17)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/epic_realism/run.sh \
  --prompt 'a photograph of a wooden bench under a maple tree' --seed 42 \
  --output /outputs/epic_realism/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.76875**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model epic_realism
```
