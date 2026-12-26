# NVIDIA ChronoEdit 14B on MLU590

[ChronoEdit](https://huggingface.co/nvidia/ChronoEdit-14B-Diffusers/tree/26b33e0d056203dc30c733ad02b86ac225eb17d5) edits an image from a text instruction. It resizes the input to 768 × 512, generates five frames and saves the last one. The [A100 settings](../../../models/chronoedit_14b/config.json) use 50 UniPC steps, flow shift 5 and guidance 5 with temporal reasoning disabled.

## Inference

The noise generator reads two shared trigonometric tables. Build them once on an A100 with PyTorch 2.6, CUDA 12.4 and NumPy. Run this command from the repository root with the same Hugging Face cache mounted on both hosts.

```sh
python3 -m scripts.build_mlu590_sincos
```

For separate caches, copy `tianyi/a100-sincos` from the A100 cache to the same location under the MLU host's `HF_HOME` (default `~/.cache/huggingface`). The MLU server can then run independently. The first run downloads the model from Hugging Face.

The MLU runs the denoiser and VAE in BF16 and the vision encoder in FP32. Inactive components stay in host memory.

Example input · [castle.jpg](../../../models/chronoedit_14b/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/chronoedit_14b/run.sh \
  --image /workspace/tianyi/models/chronoedit_14b/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/chronoedit_14b/clay.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 edits with seeds 42–91. The normalized judge score was **0.688** on MLU590 and **0.676** on A100.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model chronoedit_14b
```
