# Step1X-Edit i1258 on MetaX C500

[Step1X-Edit i1258](https://huggingface.co/stepfun-ai/Step1X-Edit)
edits a reference image using a text instruction. The original v1.0 generator
uses [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) to
encode the image and instruction.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads the weights from Hugging Face.

Example input · [castle.jpg](../../../models/step1x_edit_i1258/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/step1x_edit_i1258/run.sh \
  --image /workspace/tianyi/models/step1x_edit_i1258/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/result.png
```

The [A100 settings](../../../models/step1x_edit_i1258/config.json)
use 28 steps, CFG 6 and size level 1024. The transformer and text encoder
run in BF16 and the autoencoder uses FP32. On C500, PyTorch computes
RMSNorm in FP32 before casting the result back to the input dtype.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) scores one output for each of 50 instructions. Seeds 42–91
are passed to the native generator.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model step1x_edit_i1258
```
