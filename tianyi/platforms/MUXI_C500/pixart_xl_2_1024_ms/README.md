# PixArt-XL/2 1024 MS on MetaX C500

PixArt-XL/2 1024 MS is a diffusion transformer that generates images from text. Both platforms load the FP16 checkpoint from Hugging Face and use 512 × 512 outputs, a seeded CPU generator, 50 DPM-Solver multistep iterations and guidance 7.5. They keep the pipeline's resolution bins and disable caption cleaning. [Published checkpoint](https://huggingface.co/PixArt-alpha/PixArt-XL-2-1024-MS/tree/b89adadeccd9ead2adcb9fa2825d3fabec48d404)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/pixart_xl_2_1024_ms/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/pixart_xl_2_1024_ms/bench.png
```

Both platforms scored 0.775 on the same 100 [GenEval prompts](../../../../evaluation/geneval/README.md).

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixart_xl_2_1024_ms
```
