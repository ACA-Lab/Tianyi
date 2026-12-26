# Bullerwins FLUX.1 Kontext Q4_K_M on Ascend 910B

Save a photo as `outputs/input.jpg`. Accept the [Kontext license](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) and sign in to Hugging Face to download the [weights](../../../models/bullerwins_kontext_gguf/config.json).

```bash
bash tianyi/platforms/Ascend_910B/bullerwins_kontext_gguf/run.sh --image /outputs/input.jpg --prompt 'Turn the photo into a watercolor.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model bullerwins_kontext_gguf
```
