# Klein RefControl Canny on Ascend 910B

Accept the [Klein Base 9B license](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) and sign in to Hugging Face. The runner downloads the [RefControl LoRA](https://huggingface.co/thedeoxen/refcontrol-FLUX.2-klein-9B-reference-canny-lora) and extracts edges from the 512 × 512 input.

```bash
bash tianyi/platforms/Ascend_910B/klein_refcontrol_canny/run.sh --image /outputs/input.jpg --prompt 'Turn the scene into a watercolor.' --output /outputs/edit.png
```

Evaluate the 50 [ImgEdit samples](../../../../evaluation/imgedit/).

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model klein_refcontrol_canny
```
