# ICEdit MoE LoRA on MLU590

ICEdit uses the unmasked half of a diptych as a reference for editing
the masked half. It runs the BF16 FLUX.1 Fill base with 28 steps,
guidance 50 and a CPU generator, matching the A100 settings. Model CPU
offload moves each component to MLU590 for its forward pass.
[Author adapter](https://huggingface.co/sanaka87/ICEdit-MoE-LoRA/tree/b244338fc5b711e2bf3813dd1dac80e38d261286)
· [Base weights and license](https://modelscope.cn/models/AI-ModelScope/FLUX.1-Fill-dev)

The launchers download the pinned base weights from ModelScope and the LoRA
from Hugging Face. Build the shared image from the repository root.

Example input · [castle.jpg](../../../models/icedit_moe_lora/castle.jpg)

```bash
docker build -t tianyi:mlu590-comfyui -f dockerfiles/Dockerfile_MLU590 dockerfiles/
bash tianyi/platforms/MLU_590/icedit_moe_lora/run.sh \
  --image /workspace/tianyi/models/icedit_moe_lora/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

The evaluator scores the cropped edits for the 50 fixed ImgEdit requests.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model icedit_moe_lora
```
