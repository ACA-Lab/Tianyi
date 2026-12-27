# Ovedrive Qwen Edit 2509 NF4 on Ascend 910B

Save an image as `outputs/input.jpg`. The runner expands the [NF4 checkpoint](https://huggingface.co/ovedrive/Qwen-Image-Edit-2509-4bit) to BF16 on CPU before loading each component on the NPU.

```bash
bash tianyi/platforms/Ascend_910B/ovedrive_qwen_edit_2509_nf4/run.sh --image /outputs/input.jpg --prompt 'Turn this image into a watercolor painting.' --output /outputs/edit.png
python3 -m evaluation.imgedit.evaluate_ascend910b --model ovedrive_qwen_edit_2509_nf4
```
