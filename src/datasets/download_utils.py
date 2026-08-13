"""Fallback download URLs for datasets blocked by the original host."""

from torchvision.datasets.cifar import CIFAR10, CIFAR100

_CIFAR_MIRRORS = {
    CIFAR10: "https://data.brainchip.com/dataset-mirror/cifar10/cifar-10-python.tar.gz",
    CIFAR100: "https://data.brainchip.com/dataset-mirror/cifar100/cifar-100-python.tar.gz",
}


def use_cifar_mirror(dataset_cls: type) -> None:
    mirror_url = _CIFAR_MIRRORS.get(dataset_cls)
    if mirror_url is not None:
        dataset_cls.url = mirror_url
