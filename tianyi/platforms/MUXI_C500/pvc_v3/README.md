# PVC v3 on MetaX C500

[PVC v3](https://huggingface.co/p1atdev/pvc-v3) is a Stable Diffusion fine-tune for generating images of PVC figurines.

## Inference

Build the shared image from the repository root. Set `MUXI_RENDER_DEVICE` to the render node assigned to your card. The first run downloads the weights to the Hugging Face cache.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/pvc_v3/run.sh \
  --prompt 'pvc, masterpiece, best quality, a dragon figurine on a wooden shelf' --seed 42 --output /outputs/sample.png
```

The paired A100 and C500 runs follow the [single-stage Diffusers example](https://huggingface.co/p1atdev/pvc-v3/blob/1222cea362bfa36297519969d9b0fcf88ef1c9f6/README.md) with FP16, 768 × 768, 20 PNDM steps and guidance 7. Both use PyTorch SDPA in place of xFormers and eager attention for CLIP. The repository’s original A100 defaults are 512 × 512, 50 steps and guidance 7.5.

## Evaluation

Follow the [GenEval setup](../../../../evaluation/geneval/README.md) for the prompts and detector weights. The default run generates one image per prompt for the first 100 prompts with seeds 42–141, then scores them on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pvc_v3
```
