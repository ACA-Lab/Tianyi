# Nail Set Diffuser on MetaX C500

Nail Set Diffuser is a Stable Diffusion checkpoint for generating nail art.
The C500 launcher uses the same FP16 weights, 512 × 512 output, 50 PNDM
steps, guidance scale 7.5 and seeded CPU generator as A100.
[Published checkpoint](https://huggingface.co/ringhyacinth/nail-set-diffuser/tree/a57d1ec102623f73f915af1e858ac01b2bc9e071)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/nail_set_diffuser/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/nail_set_diffuser/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.625** and A100 scored **0.65**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nail_set_diffuser
```
