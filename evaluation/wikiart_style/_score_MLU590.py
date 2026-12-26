from evaluation.torchmetrics_fid_kid_MLU590 import score
from evaluation.wikiart_style._score import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(score)
