# SDXL Turbo TensorRT on MLU590

[SDXL Turbo](https://huggingface.co/stabilityai/sdxl-turbo) generates a 512 × 512 image in four Euler Ancestral steps with guidance set to zero. The MLU launcher reads the [TensorRT release's ONNX graphs](https://huggingface.co/stabilityai/sdxl-turbo-tensorrt/tree/2125cd5e10d66d62fbf794c9b2e379642978a2bb) and executes both CLIP encoders and the UNet with PyTorch on one MLU590. The FP32 VAE decodes the image on the same card.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images). The first run downloads the graphs, tokenizers, scheduler and VAE from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/sdxl_turbo_tensorrt/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/sdxl-turbo.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts with seeds 42–141. The detector runs in FP32 on the CPU. The score averages the single-object and two-object success rates with equal weight.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model sdxl_turbo_tensorrt
```
