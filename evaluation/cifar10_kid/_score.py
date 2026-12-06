"""Select the CIFAR-10 test images used by the GPU Inception evaluation."""

from evaluation.clean_fid._reference import cifar_class_test
from evaluation.clean_fid.feature_audit import score_references

if __name__ == "__main__":
    score_references(cifar_class_test)
