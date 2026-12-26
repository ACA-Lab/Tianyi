# Qwen Edit 2509 Workflow on MLU590

[dx8152's workflow](https://huggingface.co/dx8152/Qwen-Edit-2509-workflow) edits a photo from a text instruction. It passes the original image to Qwen and applies DiffSynth ControlNet over the entire frame. The [A100 loader](../../../models/qwen_edit_2509_workflow/infer.py) downloads the control weights, [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) and [Lightning V1.1](https://huggingface.co/lightx2v/Qwen-Image-Lightning) from Hugging Face.

## Inference

The BF16 workflow uses eight Euler steps, the simple schedule, CFG 1 and shift 3. For large images, MLU590 splits attention queries into smaller blocks while keeping the full image in view.

Example input · [castle.jpg](../../../models/qwen_edit_2509_workflow/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/qwen_edit_2509_workflow/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2509_workflow/castle.jpg \
  --prompt 'Render this scene as a watercolor.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

Generate the 50 [ImgEdit](../../../../evaluation/imgedit/README.md) edits on MLU590.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_2509_workflow
```

Share the output directory with the A100 host or copy it there. The evaluator prints the command to run on that host.

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs/qwen_edit_2509_workflow/imgedit50-mlu590" \
  scripts/run_a100.sh a100-cu124-imgedit-eval python -m evaluation.imgedit._judge
```

The same A100 judge scored the A100 edits at 0.802 and the MLU590 edits at 0.790.
