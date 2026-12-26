# Vox2

Vox2 is a Stable Diffusion checkpoint for voxel-style images. C500 and A100 use the same published weights, including the FP16 VAE, and generate 512 × 512 images with 50 PNDM steps, guidance 7.5 and a CPU random generator. [Published weights](https://huggingface.co/plasmo/vox2/tree/951a9c4a18dbb61728629bcd7e901e9ac5d0152d)

Use the shared C500 image with `MUXI_RENDER_DEVICE` set to your allocated render node. The launcher downloads the model from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/vox2/run.sh --prompt 'a voxel-style cottage next to a river' --seed 42 --output /outputs/example.png
```

Run all 100 GenEval prompts and score the images with the separate evaluator. The archived scores were 0.63750 on C500 and 0.63750 on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model vox2
```
