# Evt V2 on MetaX C500

Evt V2 is a Stable Diffusion text-to-image model. Both platforms use FP16 for denoising and decode with the bundled VAE in FP32. The shared settings generate 512 × 512 images with a seeded CPU generator, 50 DDIM steps and guidance 7.5. [Published checkpoint](https://huggingface.co/haor/Evt_V2/tree/bdfa477921d1df6704633c34772f27daa1137da4)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/evt_v2/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/evt_v2/bench.png
```

CPU rescoring reproduced all 100 original [GenEval labels](../../../../evaluation/geneval/README.md) on each platform. The final score was 0.7625 on C500 and 0.7875 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model evt_v2
```
