# CSCI 2952X Assignment 1: Visual Backbone & Linear Probing

# from __future__ import __annotations__
import os
from typing import Tuple
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as tfm
from torchvision.datasets import ImageFolder, FakeData
from transformers import ViTMAEForPreTraining, ViTMAEConfig
from datasets import load_dataset
import numpy as np
from PIL import Image

# Hyperparameters
# TODO: Add more hyperparameters. ViTMAE configs parameters
BATCH_SIZE = 64
EPOCHS = 100
NUM_CLASSES = 10
LR = 1e-4
DATA_DIR = "matthieulel/galaxy10_decals"

class Backbone(nn.Module):
    """
    Backbone wrapper for ViTMAE model.
    """

    def __init__(self, num_classes: int):
        super().__init__()

        # TODO: Tweak configs
        config = ViTMAEConfig(
            image_size=224,
            patch_size=16,
            num_channels=3,
            mask_ratio=0.75,
            decoder_num_attention_heads=16,
            decoder_hidden_size=512,
            decoder_num_hidden_layers=8,
            decoder_intermediate_size=2048,
        )

        self.model = ViTMAEForPreTraining(config)
        
    def forward(self, x):
        outputs = self.model(pixel_values=x)
        return outputs.loss, outputs.logits


class FeatureExtractor(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.encoder = backbone.model.vit

    def forward(self, x):
        outputs = self.encoder(pixel_values=x)
        sequence_output = outputs.last_hidden_state
        # Global average pooling over patches
        features = sequence_output[:, 1:, :].mean(dim=1)
        return features


class LinearProbe(nn.Module):
    def __init__(self, feature_extractor, num_features, num_classes):
        super().__init__()
        self.feature_extractor = feature_extractor
        # Freeze weights
        for param in feature_extractor.parameters():
            param.requires_grad = False
        self.layer = nn.Linear(num_features, num_classes)

    def forward(self, x):
        with torch.no_grad():
            output = self.feature_extractor(x)
        return self.layer(output)


def get_dataloaders(data_dir: str, batch_size: int = 64):
    """
    Get training and testing dataloader.

    Parameters
    ----------
    data_dir: str
        Directory path to dataset.
    batch_size: int, default=64
        Batch size.

    Returns
    -------
    Tuple[Dataloader, DataLoader]
        Tuple containing train loader and test loader.
    """
    
    # Load dataset
    dataset = load_dataset(data_dir)
    
    # Basic augmentation for training, none for test
    train_transform = tfm.Compose([
        tfm.RandomResizedCrop(224),
        tfm.RandomHorizontalFlip(),
        tfm.ToTensor(),
        tfm.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    test_transform = tfm.Compose([
        tfm.Resize(256),
        tfm.CenterCrop(224),
        tfm.ToTensor(),
        tfm.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Create loaders (transform applied during loading, not stored)
    train_loader = _make_loader(dataset['train'], train_transform, batch_size=batch_size, shuffle=True)
    test_loader = _make_loader(dataset['test'], test_transform, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader


def pretrain(
    backbone: Backbone,
    train_loader: DataLoader,
    num_classes: int,
    epochs: int=100,
    lr: float=1e-4,
    device: str="cuda") -> nn.Module:
    """
    Pretrain vision backbone implementing chosen SSL method.

    Parameters
    ----------
    backbone: nn.Module # TODO: Check type
        Vision backbone implementing chosen SSL method.
    train_loader: DataLoader
        Dataloader for training set.
    epochs: int, default=100
        Number of epochs.
    lr: float, default=1e-4
        Learning rate.
    device: str, default="cuda"
        String denoting device.

    Returns
    -------
    nn.Module
        Tuple containing trained probe and pretraining loss.
    """
    model = backbone.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    # criterion = nn.MSELoss()

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for images, _ in train_loader:
            images = images.to(device)

            # Forward pass
            loss, _ = model(images)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        #     total_loss += loss.item() * images.size(0)
        avg_loss = total_loss / len(train_loader)
        scheduler.step
        print(f"[Pretrain] Epoch {epoch+1}/{epochs}, Loss={avg_loss:.4f}, LR={scheduler.get_last_lr()[0]:.6f}")

    return model, avg_loss


def train_linear_probe(
    linear_probe: LinearProbe,
    train_loader: DataLoader,
    num_classes: int,
    epochs: int=100,
    lr: float=1e-4,
    device: str="cuda",
    backbone_requires_grad: bool=False) -> Tuple[nn.Module, int]:
    """
    Parameters
    ----------
    linear_probe: LinearProbe
        Linear probe to be trained.
    train_loader: DataLoader
        Dataloader for training set.
    epochs: int, default=100
        Number of epochs.
    lr: float, default=1e-4
        Learning rate.
    device: str, default="cuda"
        String denoting device.
    backbone_requres_grad: bool, default=False
        Boolean is False when backbone is frozen.
    
    Returns
    -------
    Tuple[nn.Module, int]
        Tuple containing trained probe and training accuracy.
    """
    model = linear_probe.to(device)
    optimizer = optim.Adam(linear_probe.layer.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    model.train()
    for epoch in range(epochs):
        total_loss, correct, count = 0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()
            count += images.size(0)

        scheduler.step
        acc = correct / count
        avg_loss = total_loss / len(train_loader)
        print(f"[Linear Probe] Epoch {epoch+1}/{epochs}, Loss={total_loss/count:.4f}, Acc={acc:.4f}")
    
    return model, avg_loss


def evaluate(model: nn.Module, test_loader: DataLoader, device: str="cuda") -> float:
    """
    Parameters
    ----------
    model: nn.Module
        Model to be evaluated.
    test_loader: Dataloader
        Dataloader for testing set.
    device: str, default="cuda"
        String denoting device.

    Returns
    -------
    float
        Evaluation accuracy.
    """
    model.eval()
    correct, count = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()
            count += images.size(0)
    acc = correct / count
    print(f"[Test] Accuracy: {acc:.4f}")
    return acc


def _make_loader(dataset, transform, batch_size=64, shuffle=True):

    def collate_fn(batch):
        images = torch.stack([
            transform(Image.fromarray(np.array(item['image']))) 
            for item in batch
        ])
        labels = torch.tensor([item['label'] for item in batch])
        return images, labels
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
        num_workers=4
    )


def main():
    """
    Pretrains backbone, freezes backbone, trains linear probe, and evaluates model.
    """
    # pretraining_method = ...
    # linear_probe = ...
    # model = ...
    # TODO: Pre-train on training set.
    # train(pretraining_method, train_data, epoch, batch_size, ...)
    # TODO: Freeze backbone.
    # freeze(pretraining_metho)
    # TODO: Train linear probe on training set.
    # train(linear_probe, train_data, epoch, batch_size, ...)
    # TODO: Evaluate on test set.
    # eval(model, test_data, epoch, batch_size, ...)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Get dataloaders
    train_loader, test_loader = get_dataloaders(DATA_DIR, batch_size=BATCH_SIZE)

    # Get backbone
    # Pretrain backbone on train dataset
    backbone = Backbone(NUM_CLASSES)
    backbone, pretrain_loss = pretrain(
        backbone,
        train_loader,
        NUM_CLASSES,
        epochs=EPOCHS,
        lr=LR,
        device=device
    )
    torch.save(backbone.state_dict(), 'backbone_pretrained.pth')

    # Feature extractor
    feature_extractor = FeatureExtractor(backbone)
    feature_dim = backbone.model.config.hidden_size

    # Train linear probe on train dataset
    linear_probe = LinearProbe(feature_extractor, feature_dim, NUM_CLASSES)
    trained_linear_probe, train_loss = train_linear_probe(
        linear_probe,
        train_loader,
        NUM_CLASSES,
        epochs=EPOCHS,
        lr=LR,
        device=device,
        backbone_requires_grad=False
    )

    # Evaluate on test dataset
    eval_acc = evaluate(trained_linear_probe, test_loader, device=device)

    # Print accuracy
    print("Pretraining Loss: \t", pretrain_loss)
    print("Training Loss: \t", train_loss)
    print("Evaluation Accuracy: \t", eval_acc)

    #######################################
    print("\n=== Random Baseline ===")
    random_backbone = Backbone()  # Random initialization
    random_extractor = FeatureExtractor(random_backbone)
    random_probe = LinearProbe(random_extractor, NUM_CLASSES)
    random_probe = train_linear_probe(
        random_probe,
        train_loader,
        epochs=50,  # Fewer epochs for baseline
        lr=LR,
        device=device
    )
    random_acc = evaluate(random_probe, test_loader, device=device)
    print(f"Random Features Accuracy: {random_acc:.4f}")
    print(f"Improvement from pretraining: {(eval_acc - random_acc)*100:.2f}%")

if __name__ == "__main__":
    # _test_pipeline()
    main()
