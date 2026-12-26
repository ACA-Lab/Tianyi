# OmniConsistency on MetaX C500

[OmniConsistency](https://huggingface.co/showlab/OmniConsistency)
uses a spatial adapter to preserve the layout of a source photo while
a second adapter gives the result an oil painting style.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the two adapters from Hugging Face.

Example input · [castle.jpg](../../../models/omniconsistency/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/omniconsistency/run.sh \
  --image /workspace/tianyi/models/omniconsistency/castle.jpg \
  --prompt 'Paint the scene in oils with visible brushstrokes' \
  --seed 42 --output /outputs/result.png
```

The [A100 configuration](../../../models/omniconsistency/config.json)
pairs the spatial adapter at weight 1 with the rank-128 oil painting LoRA.
Sampling uses BF16, 20 steps, guidance 3.5 and a CPU generator at 512 × 512.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses the same oil painting adapter for all 50 edits.
The evaluator assigns seeds 42–91 and scores each edit with ImgEdit Judge.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model omniconsistency
```
