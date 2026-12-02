# Stable Diffusion 3.5 Medium

Accept Stability AI's model license on Hugging Face and sign in with `hf auth login` before the first run. The launcher mounts the host's Hugging Face cache so Diffusers can download the licensed release. The archived A100 run kept both CLIP encoders and T5 in BF16 and used the release's FlowMatch Euler scheduler. It generated 1024 × 1024 images with 40 steps, guidance scale 4.5, a T5 sequence length of 512 and a CUDA generator. [Model release](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium/tree/b940f670f0eda2d07fbb75229e779da1ad11eb80) · [Generation settings](config.json)

```bash
bash tianyi/models/stable_diffusion_3_5_medium/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/stable_diffusion_3_5_medium/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.91875**, with 79 of 80 single-object prompts and 17 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model stable_diffusion_3_5_medium
```
