# StudioGhibli.Redmond V2

StudioGhibli.Redmond V2 is an SDXL LoRA for animated illustrations. C500 and A100 apply it at scale 1.0 to the same FP16 SDXL base. Both generate 512 × 512 images in 20 Euler steps with guidance 5.0 and a seeded device generator. [Published adapter](https://huggingface.co/artificialguybr/StudioGhibli.Redmond-V2/tree/303da5a04027e0a1095fcf088bed56d2c0e7314f) · [Base model](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0/files?Revision=3bc892782d6062ef9e880390ee8b2d5d69273f38)

Build the shared C500 image and select the assigned render node. The launcher downloads the base model and adapter. [C500 setup](../whitebox_cartoonizer/README.md)

```bash
bash tianyi/platforms/MUXI_C500/studio_ghibli_redmond_v2/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

GenEval uses the first 100 prompts with seeds 42 through 141. C500 and A100 both scored **0.61875** with 71/80 single-object and 7/20 two-object prompts correct. [Evaluation protocol](../../../../evaluation/geneval/README.md)

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model studio_ghibli_redmond_v2
```
