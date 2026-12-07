# Voxel-ish

Voxel-ish is a Stable Diffusion checkpoint for voxel-style artwork. C500 and A100 use the same published weights, including the FP16 VAE, and generate 512 × 512 images with 50 PNDM steps, guidance 7.5 and a CPU random generator. [Published weights](https://huggingface.co/plasmo/voxel-ish/tree/844c9beac332b28842a3fac32a1e7971910ce8c4)

Use the shared C500 image with `MUXI_RENDER_DEVICE` set to your allocated render node. The launcher downloads the model from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/voxel_ish/run.sh --prompt 'a voxel-style tree house in a pine forest' --seed 42 --output /outputs/example.png
```

Run all 100 GenEval prompts and score the images with the separate evaluator. The archived scores were 0.64375 on C500 and 0.63125 on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model voxel_ish
```
