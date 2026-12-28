# Unsloth FLUX.2 Klein 9B GGUF on Ascend 910B

Edit a photo with the [Q4_K_M checkpoint](https://huggingface.co/unsloth/FLUX.2-klein-9B-GGUF). The launcher also downloads the [Qwen3 encoder](https://huggingface.co/Comfy-Org/Flux-2-Klein-9B) and [VAE](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B).

```bash
bash tianyi/platforms/Ascend_910B/unsloth_flux2_klein_9b_gguf/run.sh \
  --image /outputs/input.jpg --prompt 'Turn the scene into a watercolor.' \
  --seed 42 --output /outputs/edit.png
```

Score the 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) edits with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model unsloth_flux2_klein_9b_gguf
```
