import unittest
import os
from typing import Tuple
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torchvision.datasets import FakeData
from transformers import ViTMAEModel, ViTMAEConfig
from main import (
    Backbone,
    LinearProbe,
    FeatureExtractor,
    get_dataloaders,
    pretrain,
    train_linear_probe,
    evaluate
)

# Hyperparameters
BATCH_SIZE = 64
EPOCHS = 1
LR = 1e-4
NUM_CLASSES = 10
DATA_DIR = "matthieulel/galaxy10_decals"

class IOTest(unittest.TestCase):

    def test_backbone(self) -> None:
        """
        Test Backbone forward pass.
        """
        dummy_images = torch.randn(4, 3, 224, 224)
        backbone = Backbone(NUM_CLASSES)
        loss, logits = backbone(dummy_images)

    def test_feature_extractor(self) -> None:
        """
        Test FeatureExtractor forward pass.
        """
        dummy_images = torch.randn(4, 3, 224, 224)
        backbone = Backbone(NUM_CLASSES)
        feature_extractor = FeatureExtractor(backbone)
        features = feature_extractor(dummy_images)
    
    def test_linear_probe(self) -> None:
        """
        Test LinearProbe forward pass.
        """
        dummy_images = torch.randn(4, 3, 224, 224)
        backbone = Backbone(NUM_CLASSES)
        feature_extractor = FeatureExtractor(backbone)
        feature_dim = backbone.model.config.hidden_size
        linear_probe = LinearProbe(feature_extractor, feature_dim, NUM_CLASSES)
        output = linear_probe(dummy_images)

    def test_pretrain(self) -> None:
        """
        Test pretrain function.
        """
        backbone = Backbone(NUM_CLASSES)

        # Pretrain backbone on train dataset
        pretrained_backbone, pretrain_loss = pretrain(
            backbone,
            dummy_loader,
            NUM_CLASSES,
            epochs=EPOCHS,
            lr=LR,
            device=device
        )

        # print(pretrained_backbone)

    def test_train_linear_probe(self) -> None:
        """
        Test train_linear_probe function.
        """

        backbone = Backbone(NUM_CLASSES)
        feature_extractor = FeatureExtractor(backbone)
        feature_dim = backbone.model.config.hidden_size
        linear_probe = LinearProbe(feature_extractor, feature_dim, NUM_CLASSES)

        trained_linear_probe, train_loss = train_linear_probe(
            linear_probe,
            dummy_loader,
            NUM_CLASSES,
            epochs=EPOCHS,
            lr=LR,
            device=device,
        )
        
        # print(trained_linear_probe)

    def test_get_dataloaders(self) -> None:
        """
        Test get_dataloaders function
        """

        train_loader, test_loader = get_dataloaders(DATA_DIR)

        self.assertEqual(len(train_loader.dataset), 15962)
        self.assertEqual(len(test_loader.dataset), 1774)
        self.assertEqual(len(train_loader.dataset) + len(test_loader.dataset), 17736)


    def test_backbone_is_not_trained(self) -> None:
        """
        Test if backbone is trained on galaxy dataset.
        Results should be random.
        """
        pass

if __name__ == '__main__':

    data_dir = ""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
    ])
    dummy_dataset = FakeData(size=16, image_size=(3, 224, 224), num_classes=NUM_CLASSES, transform=transform)
    dummy_loader = DataLoader(dummy_dataset, batch_size=4)

    unittest.main()
