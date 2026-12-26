# FLUX.2 Klein Base 9B NVFP4 on Ascend 910B

Place `input.jpg` in `outputs/`. The [ComfyUI workflow](../../../models/flux2_klein_base_9b_nvfp4_edit/workflow.json) uses the [Hugging Face checkpoint](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9b-nvfp4) and the encoders pinned in [config.json](../../../models/flux2_klein_base_9b_nvfp4_edit/config.json). Accept the model license and sign in to Hugging Face before downloading.

```bash
bash tianyi/platforms/Ascend_910B/flux2_klein_base_9b_nvfp4_edit/run.sh --image /outputs/input.jpg --prompt 'Turn the scene into a watercolor.' --output /outputs/edit.png
```

Evaluate all 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model flux2_klein_base_9b_nvfp4_edit
```
