# NextStep-1-Large-Edit on MLU590

[NextStep-1-Large-Edit](https://huggingface.co/stepfun-ai/NextStep-1-Large-Edit/tree/bac0d9ff590906759a41292124c3b7fe6979b689)
is StepFun's autoregressive image editor. It takes a source image and an instruction,
then generates the edited image as a sequence of continuous visual tokens.

## Inference

Build the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images). The first run downloads the checkpoint
from Hugging Face. The runner center-crops the source to the closest supported
aspect ratio and adds the image token to the prompt. It generates a 512 × 512
image in 50 sampling steps using BF16.

Example input · [castle.jpg](../../../models/nextstep_1_large_edit/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/nextstep_1_large_edit/run.sh \
  --image /workspace/tianyi/models/nextstep_1_large_edit/castle.jpg \
  --prompt 'Transfer the image into a hand-sculpted claymation style.' \
  --seed 42 --output /outputs/edited.png
```

## ImgEdit

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model nextstep_1_large_edit
```

The [ImgEdit evaluator](../../../../evaluation/imgedit/) downloads the benchmark
and Judge from Hugging Face. It runs 50 single-turn edits with seeds 42–91 and
scores each result on three criteria. The archived MLU590 mean was 3.24/5
(0.648 normalized). Results go to `outputs/nextstep_1_large_edit/imgedit50-mlu590/`.
