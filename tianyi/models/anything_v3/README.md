# Anything v3.0

Generate one image using the FP16 Stable Diffusion pipeline on an A100.

```sh
bash tianyi/models/anything_v3/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/anything_v3/bench.png
```

The archived run used the author's Diffusers .bin components and PNDM scheduler. It generated 512 × 512 images with 20 inference steps, guidance scale 7.5, eta 0 and a CUDA random generator. [Pinned model weights](https://huggingface.co/admruul/anything-v3.0/tree/6ee5f26c14519bfe3d75e42694ed9e777b7ad7e1) · [Generation settings](config.json)

Run all 100 GenEval prompts from the repository root.

```sh
python3 evaluation/geneval/evaluate.py --model anything_v3
```

The archived November 7 rerun passed 77 of 80 single-object prompts and 5 of 20 two-object prompts. Their mean category accuracy is **0.60625**. [GenEval evaluation](../../../evaluation/geneval/README.md)
