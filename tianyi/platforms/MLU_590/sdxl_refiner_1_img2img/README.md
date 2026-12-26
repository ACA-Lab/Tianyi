# SDXL Refiner 1.0 image-to-image

The FP16 SDXL Refiner takes an existing RGB image and refines it with the
Euler discrete scheduler. It uses strength 0.3, 50 requested steps
(15 denoising steps), guidance 5, and a CPU seed. On MLU590, the VAE can
process large attention queries in blocks while keeping the source
resolution and full attention context.

The launcher downloads the pinned FP16 files to the shared Hugging Face
cache. [Model weights](https://huggingface.co/stabilityai/stable-diffusion-xl-refiner-1.0/tree/5d4cfe854c9a9a87939ff3653551c2b3c99a4356)

Example input · [castle.jpg](../../../models/sdxl_refiner_1_img2img/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/sdxl_refiner_1_img2img/run.sh \
  --image /workspace/tianyi/models/sdxl_refiner_1_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/refined.png
```

The ImgEdit evaluator prepares 50 inputs and scores the outputs using the
same prompts, dimensions, seeds and scoring rubric as the A100 benchmark.
[ImgEdit evaluation](../../../../evaluation/imgedit/README.md)

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model sdxl_refiner_1_img2img
```
