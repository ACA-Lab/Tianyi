# Replicant v3.0 on MetaX C500

Replicant v3.0 is a text-to-image model based on Waifu Diffusion 1.5 beta. C500 and A100 encode text on the CPU in FP16, then run the FP16 UNet and FP32 VAE decode on the GPU.
Both platforms generate 512 × 512 images with 50 PNDM steps, guidance 7.5 and a CPU random generator.
[Published checkpoint](https://huggingface.co/gsdf/Replicant-V3.0/tree/a4f6ee5df5b1f7b28be333a48c924614ddb52842)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/replicant_v3_0/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/replicant_v3_0/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.7375** and A100 scored **0.75**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model replicant_v3_0
```
