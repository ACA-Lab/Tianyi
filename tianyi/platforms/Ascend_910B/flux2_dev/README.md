# FLUX.2 dev on Ascend 910B

Save a photo as `outputs/input.jpg` and sign in to Hugging Face with access to [FLUX.2 dev](https://huggingface.co/black-forest-labs/FLUX.2-dev).

```bash
bash tianyi/platforms/Ascend_910B/flux2_dev/run.sh --image /outputs/input.jpg --prompt 'Turn the scene into a watercolor.' --output /outputs/edit.png
python3 -m evaluation.imgedit.evaluate_ascend910b --model flux2_dev
```
