# majicMIX realistic v6 on MetaX C500

majicMIX realistic v6 is a text-to-image Stable Diffusion checkpoint. C500 shares the original FP16 weights and A100 sampling settings, using 512 × 512 output, 50 Euler steps, guidance 7.5, and CPU-seeded noise. The C500 adapter computes one U-Net downsampling convolution in FP32 and returns its output in FP16. [Published checkpoint](https://huggingface.co/digiplay/majicMIX_realistic_v6/tree/9bbbcd21c37659334a0c6229935dcde88b7858b7)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned checkpoint from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/majicmix_realistic_v6/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

On the same 100 GenEval prompts, the mean category accuracy was **0.7625** on C500 and **0.7375** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model majicmix_realistic_v6
```
