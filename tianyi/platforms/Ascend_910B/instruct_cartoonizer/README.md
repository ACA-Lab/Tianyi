# Instruction-Tuning SD Cartoonizer on Ascend 910B

Save a photo as `outputs/input.jpg`. The [weights](https://huggingface.co/instruction-tuning-sd/cartoonizer) download on first use. The input is resized to 512 × 512.

```bash
bash tianyi/platforms/Ascend_910B/instruct_cartoonizer/run.sh --image /outputs/input.jpg --prompt 'Turn the photo into a cartoon.' --output /outputs/edit.png
```

Score the 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model instruct_cartoonizer
```
