# Versatile Diffusion Dual Guided on Ascend 910B

Save a photo as `outputs/input.jpg`. The first run downloads [Versatile Diffusion](https://huggingface.co/shi-labs/versatile-diffusion) and edits the photo at 512 × 512 with 50 DDIM steps.

```bash
bash tianyi/platforms/Ascend_910B/versatile_diffusion_dual_guided/run.sh --image /outputs/input.jpg --prompt 'Turn the photo into a watercolor.' --output /outputs/edit.png
```

Score all 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model versatile_diffusion_dual_guided
```
