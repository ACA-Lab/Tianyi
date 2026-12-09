# epiCPhotoGasm on MetaX C500

epiCPhotoGasm is a Stable Diffusion checkpoint for photographic images.
C500 and A100 load the same checkpoint and use FP16, 512 × 512 output,
50 DDIM steps, guidance 7.5 and CPU-seeded noise.
[Published checkpoint](https://huggingface.co/Yntec/epiCPhotoGasm/tree/1bf292cfcf95e0f055838a71645b2c687c3fd597)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/epic_photogasm/run.sh \
  --prompt 'a photograph of a wooden pier on a misty lake' --seed 42 \
  --output /outputs/epic_photogasm/pier.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.76875**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model epic_photogasm
```
