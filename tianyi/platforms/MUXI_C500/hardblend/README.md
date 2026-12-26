# HARDblend on MetaX C500

[HARDblend](https://huggingface.co/theintuitiveye/HARDblend/tree/b06393eb67975446cfb26395fd1c4c6ee9b68ca4)
is a Stable Diffusion 1.5 model for photorealistic portraits.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run
downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/hardblend/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/hardblend/sample.png
```

The FP16 pipeline uses the bundled VAE. The initial noise follows the A100 Philox sequence for each seed. It follows the author’s demo with 25 DPM-Solver multistep updates and guidance 7.5 at 512 × 512.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. The score averages single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hardblend
```
