# LCM-LoRA for SDXL on MetaX C500

LCM-LoRA edits a source image with a short SDXL sampling schedule. The launcher fuses the published LoRA into SDXL Base 1.0 in FP16 and resizes the input to 1024 × 1024. It requests four steps with strength 0.6 and guidance 1.0. [LoRA weights](https://huggingface.co/latent-consistency/lcm-lora-sdxl/tree/a18548dd4956b174ec5b0d78d340c8dae0a129cd) · [SDXL base weights](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b)

## Inference

Follow the [C500 setup](../README.md#setup) to build the image and select your card.

Example input · [castle.jpg](../../../models/lcm_lora_sdxl/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/lcm_lora_sdxl/run.sh \
  --image /workspace/tianyi/models/lcm_lora_sdxl/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

To reproduce the paired ImgEdit scores, prepare the 50 inputs and generate
the edits on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model lcm_lora_sdxl --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model lcm_lora_sdxl --phase generate
```

Share or copy `outputs/lcm_lora_sdxl/imgedit50_muxic500/`
to the same path on the A100 host. Score the edits there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model lcm_lora_sdxl --phase score --a100-judge
```

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) evaluates 50 edits against their source images and instructions. The accepted C500 score was **0.552**.
