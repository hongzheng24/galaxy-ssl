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
from tqdm import tqdm

message = 'Hello World. Lets explore the galaxies!'
print(f'#######################################\n{message}\n#######################################')

DATA_DIR = "matthieulel/galaxy10_decals"

# Hyperparameters
BATCH_SIZE = 64
EPOCHS = 100
NUM_CLASSES = 10
LR = 1e-4

# ViTMAE Config parameters
IMAGE_SIZE = 224
PATCH_SIZE = 16
NUM_CHANNELS = 3
MASK_RATIO = 0.75
DECODER_NUM_ATTENTION_HEADS = 16
DECODER_HIDDEN_SIZE = 512
DECODER_NUM_HIDDEN_LAYERS = 8
DECODER_INTERMEDIATE_SIZE = 2048


class Backbone(nn.Module):
    """
    Backbone wrapper for ViTMAE model.
    """

    def __init__(
        self,
        num_classes: int=10,
        image_size: int=224,
        patch_size: int=16,
        num_channels: int=3,
        mask_ratio: int=0.75,
        decoder_num_attention_heads: int=16,
        decoder_hidden_size: int=512,
        decoder_num_hidden_layers: int=8,
        decoder_intermediate_size: int=2048
    ):
        super().__init__()

        # TODO: Tweak configs
        config = ViTMAEConfig(
            image_size=image_size,
            patch_size=patch_size,
            num_channels=num_channels,
            mask_ratio=mask_ratio,
            decoder_num_attention_heads=decoder_num_attention_heads,
            decoder_hidden_size=decoder_hidden_size,
            decoder_num_hidden_layers=decoder_num_hidden_layers,
            decoder_intermediate_size=decoder_intermediate_size,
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
    """Get dataloaders with proper image handling"""
    
    # Load dataset
    dataset = load_dataset(data_dir)
    # print('Dataset 0th example: ', dataset['train'][0])
    # print('Dataset 0th type: ', dataset['train'][0].type)

    
    # Define transforms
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
    
    # Custom collate function that handles PIL images
    def collate_fn_train(batch):
        # Convert PIL images to tensors
        if isinstance(batch[0], dict):
            images = [train_transform(item['image']) for item in batch]
            labels = [item['label'] for item in batch]
        else:
            images = [train_transform(item[0]) for item in batch]
            labels = [item[1] for item in batch]

        images = torch.stack(images)
        labels = torch.tensor(labels)
        return images, labels
    
    def collate_fn_test(batch):
        # Convert PIL images to tensors
        if isinstance(batch[0], dict):
            images = [test_transform(item['image']) for item in batch]
            labels = [item['label'] for item in batch]
        else:
            images = [test_transform(item[0]) for item in batch]
            labels = [item[1] for item in batch]

        images = torch.stack(images)
        labels = torch.tensor(labels)
        return images, labels
    
    # Create dataloaders    
    train_loader = DataLoader(
        dataset['train'],
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn_train,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        dataset['test'],
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn_test,
        pin_memory=True
    )
    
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
        with tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}") as pbar:
            for images, _ in pbar:
                images = images.to(device)

                # Forward pass
                loss, _ = model(images)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

        #     total_loss += loss.item() * images.size(0)
        avg_loss = total_loss / len(train_loader)
        scheduler.step()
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
        with tqdm(train_loader, desc=f"Linear Epoch {epoch+1}/{epochs}") as pbar:
            for images, labels in pbar:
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

        scheduler.step()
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


def run_experiments(self, experiment: str=None):

    print(
        '##############################\n',
        'Running experiments\n',
        '###############################\n'
    )

    epoch_experiment_batch = [
        {'name': 'epochs50', 'epochs': 50},
        {'name': 'epochs100', 'epochs': 100},
        {'name': 'epochs200', 'epochs': 200},
    ]
    
    mask_experiment_batch = [
        {'name': 'mask50', 'mask_ratio': 0.50},
        {'name': 'mask75', 'mask_ratio': 0.75},
        {'name': 'mask90', 'mask_ratio': 0.90},
    ]

    patch_experiment_batch = [
        {'name': 'patch8', 'patch_size': 8},
        {'name': 'patch16', 'patch_size': 16},
        {'name': 'patch31', 'patch_size': 32},
    ]

    if experiment is not None:
        if experiment == 'epochs':
            batches = [[epoch_experiment_batch]]
        elif experiment == 'mask ratio':
            batches = [[mask_experiment_batch]]
        elif experiment == 'patch size':
            batches = [[patch_experiment_batch]]
        else:
            raise ValueError('Invalid input. Experiment must be one of the following: \'epochs\', \'mask ratio\', \'patch size\'.' )
    else:
        batches = [epoch_experiment_batch, mask_experiment_batch, patch_experiment_batch]
    
    batch_results = []
    for batch in batches:
        experiment_results = []
        for experiment in batch:
            eval_acc = self.run_experiments_helper(experiment)
            experiment_results.append((
                experiment.get('name', 'Unknown Test'),
                eval_acc
            ))
        batch_results.append(experiment_results)
    

    print("\n=== Experiment Results ===")

    for experiment_results in batch_results:
        for result in experiment_results:
            print(f'Experiment: {result[0]} \t Accuracy: {result[1]}')

    print("\n=== Experiments Completed ===")

    pass


def run_experiments_helper(self, experiment: list[dict]):

    name = experiment.get('name', 'Unknown Test')

    print(f"\n{'='*70}")
    print(f"RUNNING: {name}")
    print(f"{'='*70}")
    print(f"Experiment: {experiment}")

    mask_ratio = experiment.get('mask_ratio', MASK_RATIO)
    epochs = experiment.get('epochs', EPOCHS)
    patch_size = experiment.get('patch_size', PATCH_SIZE)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Get dataloaders
    train_loader, test_loader = get_dataloaders(DATA_DIR, batch_size=BATCH_SIZE)

    # Get backbone
    # Pretrain backbone on train dataset
    backbone = Backbone(
        patch_size=patch_size,
        mask_ratio=mask_ratio
    )
    
    backbone, pretrain_loss = pretrain(
        backbone,
        train_loader,
        NUM_CLASSES,
        epochs=epochs,
        lr=LR,
        device=device
    )
    torch.save(backbone.state_dict(), f'backbone_pretrained_experiment_{name}.pth')

    # Feature extractor
    feature_extractor = FeatureExtractor(backbone)
    feature_dim = backbone.model.config.hidden_size

    # Train linear probe on train dataset
    linear_probe = LinearProbe(feature_extractor, feature_dim, NUM_CLASSES)
    trained_linear_probe, train_loss = train_linear_probe(
        linear_probe,
        train_loader,
        NUM_CLASSES,
        epochs=epochs,
        lr=LR,
        device=device,
        backbone_requires_grad=False
    )

    # Evaluate on test dataset
    eval_acc = evaluate(trained_linear_probe, test_loader, device=device)
    return eval_acc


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
    backbone = Backbone(
        num_classes=NUM_CLASSES,
        image_size=IMAGE_SIZE,
        patch_size=PATCH_SIZE,
        num_channels=NUM_CHANNELS,
        mask_ratio=MASK_RATIO,
        decoder_num_attention_heads=DECODER_NUM_ATTENTION_HEADS,
        decoder_hidden_size=DECODER_HIDDEN_SIZE,
        decoder_num_hidden_layers=DECODER_NUM_HIDDEN_LAYERS,
        decoder_intermediate_size=DECODER_INTERMEDIATE_SIZE
    )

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


if __name__ == "__main__":

    main()

    ## Run mask ratio experiment
    # run_experiments('mask ratio')

    ## Run epochs experiment
    # run_experiments('epochs')

    ## Run patch size experiment
    # run_experiments('patch size')

    ## Run all experiments
    # for experiment in ['epochs', 'mask ratio', 'patch size']:
    #     run_experiments(experiment=experiment)

    