# Cats Musical Diffusion on MetaX C500

Cats Musical Diffusion is a text-to-image Stable Diffusion checkpoint. Both platforms use the published components, including the bundled VAE, with FP16, PNDM, 25 steps and guidance 7.5 at 512×512. [Hugging Face checkpoint](https://huggingface.co/dallinmackay/Cats-Musical-diffusion/tree/90d20ad3c7697c8181644e057843a25ea9dcf513)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/cats_musical_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The evaluation generates one image per GenEval prompt on the first 100 prompts in file order. Both archived runs scored 0.58125. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cats_musical_diffusion
```
