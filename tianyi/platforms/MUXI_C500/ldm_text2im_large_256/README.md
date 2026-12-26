# CompVis LDM Text-to-Image Large 256 on MetaX C500

[CompVis LDM Text-to-Image Large 256](https://huggingface.co/CompVis/ldm-text2im-large-256/tree/30de525ca11a880baea4962827fb6cb0bb268955)
uses a BERT text encoder and a latent diffusion model to generate 256 × 256 images.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run
downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/ldm_text2im_large_256/run.sh \
  --prompt 'a painting of a squirrel eating a burger' --seed 42 \
  --output /outputs/ldm_text2im_large_256/sample.png
```

The FP32 pipeline uses 50 DDIM steps, guidance 6 and eta 0.3. A CPU generator supplies both the initial noise and the noise at each DDIM step.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. The score averages single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ldm_text2im_large_256
```
