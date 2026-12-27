"""Score face swaps on the 50 Rapidata pairs with ImgEdit Judge on Ascend 910B."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(benchmark="rapidata_swap", ascend=True)
