# Kandinsky 2.1 image editing on Ascend 910B

Use the Kandinsky 2.1 [prior](https://huggingface.co/kandinsky-community/kandinsky-2-1-prior) and [decoder](https://huggingface.co/kandinsky-community/kandinsky-2-1) with the PyTorch 2.6 CPU generator. Save the source as `outputs/input.jpg`.

```bash
bash tianyi/platforms/Ascend_910B/kandinsky_2_1_img2img/run.sh --image /outputs/input.jpg --prompt "Paint the scene in watercolor" --output /outputs/edit.png
```

The 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) edits scored 0.45 on both 910B and A100.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model kandinsky_2_1_img2img
```
