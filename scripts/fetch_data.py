"""Download the public datasets used for the real-trace experiments (CIFAR-10/100, FashionMNIST; ~0.4 GB total)."""
import os, sys
import torchvision
root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")
names = sys.argv[1:] or ["CIFAR10", "CIFAR100", "FashionMNIST"]
for n in names:
    for train in (True, False):
        getattr(torchvision.datasets, n)(root, train=train, download=True)
print("ok", names)
