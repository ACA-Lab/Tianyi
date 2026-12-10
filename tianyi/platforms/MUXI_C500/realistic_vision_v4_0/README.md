# Realistic Vision V4.0 on MetaX C500

Realistic Vision V4.0 is a Stable Diffusion 1.5 checkpoint for photographic
images. The C500 launcher uses the A100 configuration with an FP16 text
encoder and UNet, an FP32 VAE decoder, and 50 DEIS steps at guidance 7.5.

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the pinned Diffusers components on
first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Model weights](https://huggingface.co/SG161222/Realistic_Vision_V4.0_noVAE/tree/1685907c0283c7278ba26c5fe561506f564b48d3)

```sh
bash tianyi/platforms/MUXI_C500/realistic_vision_v4_0/run.sh \
  --prompt 'a photograph of a cobbler at work' --seed 42 --output /outputs/cobbler.png
```

## Evaluation

The 100-prompt GenEval run uses the same 512 × 512 output size and CPU seeds
42 through 141 on both platforms. GenEval scored 0.825 on C500 and 0.850 on
A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realistic_vision_v4_0
```
