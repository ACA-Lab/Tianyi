"""Score the panoramas or cubemap faces on the first MLU."""

import argparse

import packaging.version
import pkg_resources

from tianyi.platforms.MLU_590.precision import set_precision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metric", choices=("reference", "vbench"))
    args = parser.parse_args()
    set_precision()
    pkg_resources.packaging = packaging
    if args.metric == "reference":
        from .reference import main as score
    else:
        from .vbench import main as score
    score("mlu:0")


if __name__ == "__main__":
    main()
