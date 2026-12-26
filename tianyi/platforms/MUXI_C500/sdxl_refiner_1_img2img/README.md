# SDXL 1.0 Refiner on MetaX C500

The [SDXL refiner](https://huggingface.co/stabilityai/stable-diffusion-xl-refiner-1.0) edits a source photo directly. It takes an RGB image and an instruction.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads the weights from Hugging Face.

Example input · [castle.jpg](../../../models/sdxl_refiner_1_img2img/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/sdxl_refiner_1_img2img/run.sh \
  --image /workspace/tianyi/models/sdxl_refiner_1_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/result.png
```

The FP16 pipeline preserves the input dimensions. It uses a CPU generator, 50 steps,
strength 0.3 and guidance 5. Large images use smaller attention blocks to limit memory use.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) scores the 50 edits at their original resolutions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model sdxl_refiner_1_img2img
```
