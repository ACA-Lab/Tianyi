# UMO for OmniGen2

UMO fuses its rank-512 image-editing adapter into OmniGen2's attention projections at scale 1. The BF16 pipeline uses one A100 with model CPU offload. It receives the original RGB photo and instruction, requests 1024 × 1024 output with resolution alignment, and samples 50 steps with text guidance 5, image guidance 2 and a CPU generator. The configuration preserves the run’s negative prompt, input pixel cap and 1024-token limit. The image includes the OmniGen2 source revision selected by UMO. The loader retrieves the recorded transformer configuration and the three other component folders from ModelScope. [Adapter](https://huggingface.co/bytedance-research/UMO/tree/3ae6b3a107aef38c3ee2bb1ab824ac473457e895) · [Base](https://modelscope.cn/models/OmniGen2/OmniGen2/files?Revision=0075c382eed632e6105c7a97e32796504eb6e0d6) · [Author pipeline](https://github.com/VectorSpaceLab/OmniGen2/tree/0dc40c80d7b357c329fb73422dc7856ed625352c)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/umo_omnigen2/run.sh \
  --image /workspace/tianyi/models/umo_omnigen2/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate.py --model umo_omnigen2
```

Archived run `M000281-edit-04` scored 50 images with a mean of **3.33/5 (0.666)**. Eleven responses violated the rubric’s score-order instruction and remained in the mean. [Benchmark and Judge](../../../evaluation/imgedit/README.md)
