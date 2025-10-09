# CSCI 2952X Assignment 1: Visual Backbone & Linear Probing

# from __future__ import __annotations__
from typing import Tuple
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torchvision.datasets import FakeData
from transformers import ViTMAEForPreTraining, ViTMAEConfig
import timm   # for pretrained ViTs
import os

# TODO: Modify code for chosen SSL method.
# TODO: Implement code.

# Hyperparameters
BATCH_SIZE = 32
EPOCHS = 100
NUM_CLASSES = 10
LR = 1e-4
MASK_RATIO = 0.75

class BackboneWrapper(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()

        # TODO: Tweak configs
        config = ViTMAEConfig(
            image_size=224,
            patch_size=16,
            num_channels=3,
            mask_ratio=MASK_RATIO,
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
        self.layernorm = backbone.model.layernorm

    def forward(self, x):
        outputs = self.vit(pixel_values=x)
        sequence_output = outputs.last_hidden_state
        # Global average pooling over patches
        features = sequence_output[:, 1:, :].mean(dim=1)
        features = self.layernorm(features)
        return features


class LinearProbe(nn.Module):
    def __init__(self, feature_extractor, num_classes):
        super().__init__()
        self.feature_extractor = feature_extractor
        # Freeze weights
        for param in feature_extractor.parameters():
            param.requires_grad = False
        self.layer = nn.Linear(feature_extractor.num_features, num_classes)

    def forward(self, x):
        with torch.no_grad():
            output = self.feature_extractor(x)
        return self.layer(output)

# TODO: Implement get_dataloaders
def get_dataloaders(data_dir: str, batch_size: int=64) -> Tuple[DataLoader, DataLoader, int]:
    """
    Gets training and testing dataloader.

    Parameters
    ----------
    data_dir: str
        Directory path to dataset.
    batch_size: int, default=64
        Batch size.

    Returns
    -------
    Tuple[Dataloader, DataLoader, int]
        Tuple containing train loader, test loader, and number of clases.
    """

    train_tfms = T.Compose([
        T.RandomResizedCrop(224),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    test_tfms = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_dataset = ImageFolder(os.path.join(data_dir, "train"), transform=train_tfms)
    test_dataset = ImageFolder(os.path.join(data_dir, "test"), transform=test_tfms)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    return train_loader, test_loader, len(train_dataset.classes)

def pretrain(
    backbone: BackboneWrapper,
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
    optimizer = optim.Adam(linear_probe.classifier.parameters(), lr=lr)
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
        # acc = correct / count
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

    data_dir = ""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Get dataloaders
    train_loader, test_loader, num_classes = get_dataloaders(data_dir, batch_size=BATCH_SIZE)

    # Get backbone
    # Pretrain backbone on train dataset
    backbone = BackboneWrapper(num_classes)
    backbone, pretrain_loss = pretrain(
        backbone,
        train_loader,
        num_classes,
        epochs=EPOCHS,
        lr=LR,
        device=device
    )
    torch.save(backbone.state_dict(), 'backbone_pretrained.pth')

    # Feature extractor
    feature_extractor = FeatureExtractor(backbone)
    feature_dim = backbone.model.config.hidden_size

    # Train linear probe on train dataset
    linear_probe = LinearProbe(feature_extractor, num_classes)
    trained_linear_probe, train_loss = train_linear_probe(
        linear_probe,
        train_loader,
        num_classes,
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
    random_backbone = BackboneWrapper()  # Random initialization
    random_extractor = FeatureExtractor(random_backbone)
    random_probe = LinearProbe(random_extractor, num_classes)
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
