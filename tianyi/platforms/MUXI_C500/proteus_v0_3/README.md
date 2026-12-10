# Proteus v0.3 on MetaX C500

Proteus v0.3 is an SDXL checkpoint for generating images from text.
The shared inference settings use FP16 weights, 512 × 512 images,
50 Euler steps and guidance scale 7.5.
[Published checkpoint](https://huggingface.co/dataautogpt3/ProteusV0.3/tree/915e423763ae349867d2f5b74a0ee750535e3fd2)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/proteus_v0_3/run.sh \
  --prompt 'a ceramic vase on a wooden table beside a window' --seed 42 \
  --output /outputs/proteus_v0_3/vase.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.825**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model proteus_v0_3
```
