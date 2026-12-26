# Qwen Edit Anything2Real Alpha on MLU590

[Anything2Real Alpha](https://huggingface.co/lrzjason/QwenEdit-Anything2Real_Alpha) is a LoRA for Qwen Image Edit 2509 that turns illustrations into photographic images. The loader downloads both checkpoints from Hugging Face and keeps the BF16 model on one MLU590.

## Inference

Example input · [avatar.png](../../../models/qwen_edit_anything_to_real/avatar.png)

~~~sh
tianyi/platforms/MLU_590/qwen_edit_anything_to_real/run.sh \
  --image /workspace/tianyi/models/qwen_edit_anything_to_real/avatar.png \
  --prompt 'Render this illustration as a photograph. Keep the pose.' \
  --seed 42 --output /outputs/edit.png
~~~

The model resizes the input to 512 × 512 RGB and runs 30 steps with LoRA weight 0.8 and true CFG 4.

## ImgEdit

~~~sh
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_anything_to_real
~~~

The evaluator prepares the same 50 edits as the A100 run, then scores each image with ImgEdit Judge. Images and scores go to `outputs/qwen_edit_anything_to_real/imgedit50-mlu590/`.
