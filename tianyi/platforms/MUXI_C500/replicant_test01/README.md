# Replicant Test01 on MetaX C500

Replicant Test01 is a Stable Diffusion 2 checkpoint for text-to-image
generation. The runner downloads the
[Replicant weights](https://huggingface.co/gsdf/Replicant/tree/a493e7dad4f44017ed03d4d7741abbb7ddef48c3)
from Hugging Face and the [pipeline configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2)
from ModelScope. It uses the A100 settings of 512 × 512, 50 PNDM steps with
`v_prediction`, guidance 7.5, and FP32 VAE decoding.

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node. Run these commands from the repository root.

```bash
bash tianyi/platforms/MUXI_C500/replicant_test01/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/replicant_test01/bench.png
python3 -m evaluation.geneval.evaluate_MUXIC500 --model replicant_test01
```

The [GenEval evaluation](../../../../evaluation/geneval/README.md) generates
one image per prompt and reports object presence and count accuracy.
