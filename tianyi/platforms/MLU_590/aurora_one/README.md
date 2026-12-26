# Aurora ONE on MLU590

[Aurora ONE](https://huggingface.co/SweetLuna/Aurora/tree/32ec89306a63bb652166a4e59c98f9f051835e5e) is a Stable Diffusion 1.5 checkpoint for anime illustrations. The A100 and MLU590 benchmarks use the text encoder, UNet and VAE from the same FP16 file.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images). The first run downloads the checkpoint and SD 1.5 configuration from Hugging Face. The CPU draws the initial noise and the MLU generates a 512 × 512 image with 50 PNDM steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/aurora_one/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/aurora.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md#mlu590) uses the first 100 prompts and seeds 42–141. The shared image runs the detector on CPU, as in the archived run. The score averages the single-object and two-object accuracies.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model aurora_one
```

Results are saved in `outputs/aurora_one/geneval100-mlu590/geneval_metrics.json`.
