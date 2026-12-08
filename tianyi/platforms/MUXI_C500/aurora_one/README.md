# Aurora ONE FP16

Aurora ONE is a Stable Diffusion 1.5 checkpoint for text-to-image generation. The launcher downloads the public FP16 release and uses its text encoder, UNet and VAE on both platforms. [Published weights](https://huggingface.co/SweetLuna/Aurora/tree/32ec89306a63bb652166a4e59c98f9f051835e5e)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/aurora_one/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/aurora.png
```

The separate GenEval evaluator uses the same 100 fixed prompts, 512 × 512 resolution, 50 PNDM steps, guidance 7.5 and CPU seeds 42–141 on C500 and A100. Both sets of archived images scored 0.7375 with the same scorer. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model aurora_one
```
