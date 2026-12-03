# Qwen Image Edit InScene

M001532 loads Peter Omallet's InScene 0.7 LoRA into the BF16 Qwen Image Edit base with sequential CPU offload on one A100. The selected workflow resizes the RGB source to 512 × 512 and sends the original instruction. [InScene adapter](https://huggingface.co/peteromallet/Qwen-Image-Edit-InScene/tree/633967b3b1de7dcdac588470f0ba4ab66e1cb291) · [Base](https://huggingface.co/Qwen/Qwen-Image-Edit/tree/ac7f9318f633fc4b5778c59367c8128225f1e3de)

```sh
python3 evaluation/imgedit/evaluate.py --model peteromallet_qwen_edit_inscene
```

Run `M001532-edit-08` used 50 steps, true CFG 4, a one-space negative prompt and CPU seeds 42–91. The ImgEdit Judge mean over 50 edits was **3.39/5 = 0.678**, including 13 responses with a score-order violation. [Evaluation protocol](../../../evaluation/imgedit/README.md)
