# USO on MLU590

USO uses a [rank-128 adapter](https://huggingface.co/bytedance-research/USO/tree/18feb32b915cd0c577eb43fbcaf28a593bb629f5) to keep a subject’s identity across prompts. The launcher downloads the author’s [portrait](https://raw.githubusercontent.com/bytedance/USO/6587514aa3adf8e8f46e5f7e804239651d30b32d/assets/gradio_examples/identity1.jpg) and verifies its SHA-256 before inference. Both platforms use [the same settings](../../../models/uso/config.json) for FLUX.1-dev. The MLU generates 512 × 512 images in 25 steps with guidance 4.

## Inference

Run from the repository root with the shared MLU590 image. The launcher fetches weights from Hugging Face and ModelScope. For a new cache, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host.

```bash
bash tianyi/platforms/MLU_590/uso/run.sh \
    --prompt "a portrait of a person in a blue coat" \
    --seed 42 --output /outputs/uso.png
```

## GenEval

All 100 prompts use the same portrait. The detector checks whether the requested objects appear in the generated image. The [GenEval run](../../../../evaluation/geneval/README.md) used the CPU detector and scored **0.91875** on MLU590 and **0.91875** on the approved A100 rerun. The VAE samples from the device’s default random stream, so a repeat run can produce different images.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model uso
```
