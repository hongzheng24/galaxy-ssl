import unittest
from typing import Tuple
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torchvision.datasets import FakeData
from transformers import ViTMAEModel, ViTMAEConfig
from main import get_dataloaders, pretrain, train_linear_probe, evaluate, BackboneWrapper, LinearProbe, FeatureExtractor
import timm   # for pretrained ViTs
import os


# Hyperparameters
batch_size = 64
epochs = 2
lr = 1e-4
num_classes = 10

class IOTest(unittest.TestCase):

    def test_backbone(self):
        ## Test backbone foward pass
        dummy_images = torch.randn(4, 3, 224, 224)
        backbone = BackboneWrapper(num_classes=0)
        loss, logits = backbone(dummy_images)

    def test_pretrain(self):
        backbone = BackboneWrapper(num_classes)

        # Pretrain backbone on train dataset
        pretrained_backbone, pretrain_loss = pretrain(
            backbone,
            loader,
            num_classes,
            epochs=epochs,
            lr=lr,
            device=device
        )

        print(pretrained_backbone)

    def test_train_linear_probe(self):

        dataset = FakeData(size=16, image_size=(3, 224, 224), num_classes=10, transform=transform)
        loader = DataLoader(dataset, batch_size=4)

        backbone = BackboneWrapper(num_classes)
        feature_extractor = FeatureExtractor(backbone)
        linear_probe = LinearProbe(feature_extractor, num_classes)

        trained_linear_probe, train_loss = train_linear_probe(
            linear_probe,
            loader,
            num_classes,
            epochs=epochs,
            lr=lr,
            device=device,
        )
        
        print(trained_linear_probe)

    def test_get_dataloaders(self):
        pass

    def test_backbone_is_not_trained(self):
        pass

if __name__ == '__main__':

    data_dir = ""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
    ])
    dataset = FakeData(size=16, image_size=(3, 224, 224), num_classes=num_classes, transform=transform)
    loader = DataLoader(dataset, batch_size=4)

    # test_foward_pass()
    # test_dry_training_step()
    # test_dataloader()
    # test_pipeline()

    unittest.main()
