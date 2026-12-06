# Stable Diffusion v1.4 on MetaX C500

Stable Diffusion v1.4 is a text-to-image model. The C500 runner uses the A100 inference code and the same FP16 checkpoint with 512 × 512 images, 20 requested PNDM steps, and guidance 7.5. It downloads the pinned weights on first use. [Stable Diffusion v1.4 weights](https://huggingface.co/CompVis/stable-diffusion-v1-4/tree/133a221b8aa7292a167afc5127cb63fb5005638b)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/stable_diffusion_v1_4/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/sd14.png
```

## Evaluation

The 100-prompt GenEval run scored **0.650** on C500 and **0.625** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model stable_diffusion_v1_4
```
