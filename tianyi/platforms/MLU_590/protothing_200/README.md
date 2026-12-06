# ProtoThing 200 on MLU590

The archived MLU590 run used ZestyFusion 200, a merged Stable Diffusion checkpoint published in the ProtoThing 200 repository. The runner loads its own UNet, text encoder and VAE in FP16 with the Stable Diffusion 1.5 configuration. It generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Checkpoint](https://huggingface.co/NiteStormz/ProtoThing_200/blob/2fe0c2ab8010ff64ed6883d3a297cf045cdb4f19/ZestyFusion_200.safetensors) · [Base configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the checkpoint and base configuration from Hugging Face. The command writes `outputs/protothing_200/sample.png` with the default output mount.

```sh
bash tianyi/platforms/MLU_590/protothing_200/run.sh \
  --prompt 'a watercolor illustration of an old railway station' \
  --seed 42 --output /outputs/protothing_200/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.72500**, with 76/80 and 10/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model protothing_200
```

Images, detector results and `geneval_metrics.json` go to `outputs/protothing_200/geneval100-mlu590/`.
