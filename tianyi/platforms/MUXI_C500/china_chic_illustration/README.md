# China Chic Illustration on MetaX C500

China Chic Illustration is a Stable Diffusion checkpoint for
Chinese-style illustrations. C500 uses the same weights and inference
code as A100. Both platforms generate 512 × 512 images in FP16 with
50 PNDM steps, guidance 7.5 and CPU-seeded noise.
[Published checkpoint](https://huggingface.co/tilake/China-Chic-illustration/tree/d475cefb689b2145d4f6de0a3d24df4cf4b9db25)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/china_chic_illustration/run.sh \
  --prompt 'an illustration of a pavilion by a lotus pond' --seed 42 \
  --output /outputs/china_chic_illustration/pavilion.png
```

Run the same 100 GenEval prompts and seeds as A100. Both platforms
scored **0.6625**. [GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model china_chic_illustration
```
