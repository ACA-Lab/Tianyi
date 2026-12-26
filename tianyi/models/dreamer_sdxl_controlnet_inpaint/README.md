# Dreamer SDXL ControlNet Inpaint

The A100 runner loads the FP16 ControlNet from the release’s `v2` directory and the FP16 SDXL base. ImgEdit50 supplies each original RGB fixture as the control image. The pipeline uses its Euler discrete scheduler with 30 steps, guidance 7.5, ControlNet scale 1.0 and the fixture's CUDA seed. Outputs are 768 × 1280. The negative prompt is recorded in [config.json](config.json). [ControlNet revision](https://huggingface.co/destitech/controlnet-inpaint-dreamer-sdxl/tree/e37388101f7f551a0ed5a621c0d7da434f0e0124) · [SDXL revision](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/dreamer_sdxl_controlnet_inpaint/run.sh \
  --image /workspace/tianyi/models/dreamer_sdxl_controlnet_inpaint/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model dreamer_sdxl_controlnet_inpaint
```

Archived run `M000488-edit-63` generated and scored all 50 images. Its ImgEdit Judge mean was **2.55/5 (0.51)**. The 16 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
