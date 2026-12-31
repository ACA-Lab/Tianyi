# Peter Omallet Qwen Image Edit InScene on Ascend 910B

The runner resizes the input to 512 × 512, adds the scene prompt prefix, and loads [Qwen Image Edit](https://huggingface.co/Qwen/Qwen-Image-Edit/tree/ac7f9318f633fc4b5778c59367c8128225f1e3de) with [InScene 0.7](https://huggingface.co/peteromallet/Qwen-Image-Edit-InScene/tree/633967b3b1de7dcdac588470f0ba4ab66e1cb291).

```bash
bash tianyi/platforms/Ascend_910B/peteromallet_qwen_edit_inscene/run.sh \
    --image /outputs/input.jpg --prompt 'Show the kitchen from a closer angle.' --output /outputs/edit.png
```

Score the first 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model peteromallet_qwen_edit_inscene
```
