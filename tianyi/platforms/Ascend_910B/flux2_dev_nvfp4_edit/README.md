# FLUX.2 dev NVFP4 on Ascend 910B

Accept the [FLUX.2 dev NVFP4 terms](https://huggingface.co/black-forest-labs/FLUX.2-dev-NVFP4) and sign in to Hugging Face. The [workflow](../../../models/flux2_dev_nvfp4_edit/workflow.json) uses the input size, 20 Euler steps and guidance 4.

```bash
bash tianyi/platforms/Ascend_910B/flux2_dev_nvfp4_edit/run.sh --image /outputs/input.jpg --prompt 'Turn the sky pink.' --output /outputs/edit.png
python3 -m evaluation.imgedit.evaluate_ascend910b --model flux2_dev_nvfp4_edit
```
