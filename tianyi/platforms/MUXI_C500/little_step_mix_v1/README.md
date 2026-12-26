# LittleStepMix v1 on MetaX C500

LittleStepMix v1 is a Stable Diffusion checkpoint for text-to-image
generation. C500 uses the same FP16 checkpoint components as A100.
Both use 512 × 512 images, 50 DDIM steps, and guidance 7.5.
[Published checkpoint](https://huggingface.co/sazyou-roukaku/LittleStepMix/tree/4504a17252eea02003183cdcf123aa49b2e36bb2) · [SD 1.5 configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

## Inference

```sh
bash tianyi/platforms/MUXI_C500/little_step_mix_v1/run.sh \
  --prompt 'an illustration of an evening market with paper lanterns' --seed 42 \
  --output /outputs/little_step_mix_v1/market.png
```

## Evaluation

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.81875**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model little_step_mix_v1
```
