# LCM-LoRA for Stable Diffusion 1.5 on MetaX C500

LCM-LoRA edits a source image from a text prompt with an SD1.5 base model.
The runner downloads the original EMA-only checkpoint and the published
adapter, resizes the source to 512 × 512 with Lanczos, and requests four
LCM steps in FP16 with strength 0.6 and guidance 1.0.
[LCM-LoRA weights](https://huggingface.co/latent-consistency/lcm-lora-sdv1-5/tree/cf2fced511dbe7e26c8d1d397e728fbab875db4b)

```sh
bash tianyi/platforms/MUXI_C500/lcm_lora_sd15/run.sh \
  --image /outputs/input.jpg --prompt 'Transfer the image into a hand-sculpted claymation style.' \
  --seed 42 --output /outputs/edited.png
```

The [ImgEdit evaluation](../../../../evaluation/imgedit/) uses the same 50
images and instructions as A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model lcm_lora_sd15
```
