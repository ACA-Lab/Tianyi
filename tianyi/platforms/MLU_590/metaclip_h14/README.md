# MetaCLIP ViT-H/14 on MLU590

MetaCLIP compares images and text in a shared embedding space. The runner uses Meta's [FullCC 2.5B checkpoint](https://huggingface.co/facebook/metaclip-h14-fullcc2.5b/tree/ff60fc0029c2f7f7010c9a5b4869163e79903c08) in FP16.

```sh
bash tianyi/platforms/MLU_590/metaclip_h14/run.sh --image /outputs/orchid.jpg --text 'an orchid' 'a pine tree'
```

```sh
python3 evaluation/inaturalist_text/evaluate_MLU590.py --model metaclip_h14
```

The benchmark matches 100 iNaturalist photos to their scientific names and reports Recall@1 and Recall@5 in both directions. [Dataset and scoring](../../../../evaluation/inaturalist_text/README.md)
