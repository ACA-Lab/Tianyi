"""Score 50 source-derived ERP panorama edits with the ImgEdit Judge."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(benchmark="imgedit_erp", dataset_profile="a100-cu124-klein-9b-erp")
