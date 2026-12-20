# Synthetic face editing

The fixed dataset contains 50 pairs of distinct synthetic portraits from Reto Wyss’s Syn-Vis-v0 dataset. Each pair is constructed for the editing task and has no ground-truth output. The first file in `pairs.json` supplies the face and the second supplies the target person. The individual PNGs are CC0 and the dataset compilation is CC BY-SA 4.0. [Syn-Vis version and license](https://huggingface.co/datasets/retowyss/Syn-Vis-v0/tree/100262732989e77f38cd831d70a376a93735006a)

The model receives both RGB images and the fixed instruction with seeds 42–91. Its scored Judge rubric is stored beside its configuration. The evaluator sends the two original source images and the generated portrait in that order. The rubric assesses prompt compliance, visual naturalness and physical and detail integrity. The normalized score divides the 50-item mean by five. [Judge and aggregation](../imgedit/README.md)

## MetaX C500

Follow the [Klein 9B setup](../../tianyi/platforms/MUXI_C500/klein_9b_synvis_face_swap/README.md)
and run from the repository root. The evaluator downloads the
[Syn-Vis portraits](https://huggingface.co/datasets/retowyss/Syn-Vis-v0/tree/100262732989e77f38cd831d70a376a93735006a)
and the [ImgEdit Judge](https://huggingface.co/datasets/sysuyy/ImgEdit/tree/f8de753484a2b6bd37f135fd20d308b66b09a523/ImgEdit_Judge)
from Hugging Face.

```sh
python3 -m evaluation.synvis_faces.evaluate_MUXIC500 --model klein_9b_synvis_face_swap
```

The [50 ordered pairs](pairs.json) use the same instruction and CPU seeds
as A100. The normalized Judge score was **0.756** on C500 and **0.782**
on A100. These scores cover synthetic portraits only.
