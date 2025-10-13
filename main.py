# CSCI 2952X Assignment 1: Visual Backbone & Linear Probing

# from __future__ import __annotations__
import os
from typing import Tuple
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as tfm
from transformers import ViTMAEForPreTraining, ViTMAEConfig
from datasets import load_dataset
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from timm.models.layers import trunc_normal_

message = 'Hello World. Lets explore the galaxies!'
print(f'#######################################\n{message}\n#######################################')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_DIR = "matthieulel/galaxy10_decals"

# Hyperparameters
BATCH_SIZE = 64
EPOCHS = 100 #10 #50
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

CHECKPOINT_FREQ = 20
CHECKPOINT_DIR = None # Fill with your checkpoint directory
RESUME_PRETRAIN = None
RESUME_TRAIN = None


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
        decoder_intermediate_size: int=2048,
        from_pretrained: bool=False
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

        if from_pretrained is True:
            self.model = ViTMAEForPreTraining.from_pretrained("facebook/vit-mae-base", attn_implementation="sdpa").to(device)
        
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
        features = sequence_output[:, 0]  # Use CLS token
        # features = sequence_output[:, 1:, :].mean(dim=1)
        return features


class LinearProbe(nn.Module):
    def __init__(self, feature_extractor, num_features, num_classes):
        super().__init__()
        self.feature_extractor = feature_extractor
        # Freeze weights
        for param in feature_extractor.parameters():
            param.requires_grad = False

        # Add BatchNorm1d after feature extraction
        self.bn = nn.BatchNorm1d(num_features, affine=True, eps=1e-6)
        self.layer = nn.Linear(num_features, num_classes)
        
        # Initialize linear layer with truncated normal
        trunc_normal_(self.layer.weight, std=0.02)
        if self.layer.bias is not None:
            nn.init.constant_(self.layer.bias, 0)

    def forward(self, x):
        with torch.no_grad():
            output = self.feature_extractor(x)
        output = self.bn(output)
        return self.layer(output)


def get_dataloaders(data_dir: str, batch_size: int = 64):
    """Get dataloaders with proper image handling"""
    
    # Load dataset
    dataset = load_dataset(data_dir)

    
    train_transform = tfm.Compose([
        tfm.RandomResizedCrop(224, interpolation=3),
        tfm.RandomHorizontalFlip(),
        tfm.ToTensor(),
        tfm.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        # tfm.ColorJitter(brightness=0.3, contrast=0.3),
    ])

    test_transform = tfm.Compose([
        tfm.Resize(256),
        tfm.CenterCrop(224),
        tfm.ToTensor(),
        tfm.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        # tfm.ColorJitter(brightness=0.3, contrast=0.3),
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
    device: str="cuda",
    checkpoint_freq: int=1,
    checkpoint_dir: str='./checkpoints',
    checkpoint_name: str='main',
    resume_from: str=None
) -> nn.Module:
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

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    start_epoch = 0

    # Resume from checkpoint FIRST
    if resume_from and os.path.exists(resume_from):
        print(f"Resuming from checkpoint: {resume_from}")
        checkpoint = torch.load(resume_from)
        
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1

        avg_loss = checkpoint.get('loss', 'N/A')
        
        print(f"Resuming from epoch {start_epoch}")
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        last_epoch=start_epoch - 1 
    )

    model.train()
    for epoch in range(start_epoch, epochs):
        total_loss = 0
        num_batches = 0
        with tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}") as pbar:
            for images, _ in pbar:
                images = images.to(device)

                # Forward pass
                loss, _ = model(images)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                num_batches += 1
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        #     total_loss += loss.item() * images.size(0)
        avg_loss = total_loss / num_batches
        scheduler.step()
        print(f"[Pretrain] Epoch {epoch+1}/{epochs}, Loss={avg_loss:.4f}, LR={scheduler.get_last_lr()[0]:.6f}")
         # Regular checkpoint
        if (epoch + 1) % checkpoint_freq == 0:
            checkpoint_state = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': avg_loss,
                'config': {
                    'lr': lr,
                    'epochs': epochs,
                    'mask_ratio': MASK_RATIO,
                }
            }
            save_checkpoint(
                checkpoint_state,
                checkpoint_dir,
                f'{checkpoint_name}_pretrain_epoch_{epoch+1}.pth'
            )

    # Save final checkpoint
    final_checkpoint = {
        'epoch': epochs - 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'loss': avg_loss,
    }
    save_checkpoint(final_checkpoint, checkpoint_dir, f'{checkpoint_name}_pretrain_final.pth')

    return model, avg_loss


def train_linear_probe(
    linear_probe: LinearProbe,
    train_loader: DataLoader,
    num_classes: int,
    epochs: int=100,
    lr: float=1e-4,
    device: str="cuda",
    backbone_requires_grad: bool=False,
    checkpoint_freq: int=1,
    checkpoint_dir: str='./checkpoints',
    checkpoint_name: str='main',
    resume_from: str=None
) -> Tuple[nn.Module, int]:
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
    optimizer = optim.AdamW(
        list(linear_probe.bn.parameters()) + list(linear_probe.layer.parameters()), 
        lr=lr, weight_decay=0.05
    )
    criterion = nn.CrossEntropyLoss()
    start_epoch = 0

    # Resume from checkpoint
    if resume_from and os.path.exists(resume_from):
        print(f"Resuming from checkpoint: {resume_from}")
        checkpoint = torch.load(resume_from)
        
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1

        avg_loss = checkpoint.get('loss', 'N/A')
        acc = checkpoint.get('acc', 'N/A')
        
        print(f"Resuming from epoch {start_epoch}")
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        last_epoch=start_epoch - 1 
    )

    model.train()
    for epoch in range(start_epoch, epochs):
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

                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{correct/count:.4f}'
                })

        scheduler.step()
        acc = correct / count
        avg_loss = total_loss / count

        # avg_loss = total_loss / len(train_loader)

        print(f"[Linear Probe] Epoch {epoch+1}/{epochs}, Loss={total_loss/count:.4f}, Acc={acc:.4f}, LR={scheduler.get_last_lr()[0]:.6f}")
        
        # Regular checkpoint
        if (epoch + 1) % checkpoint_freq == 0:
            checkpoint_state = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': avg_loss,
                'acc': acc,
                'config': {
                    'lr': lr,
                    'epochs': epochs,
                }
            }
            save_checkpoint(
                checkpoint_state,
                checkpoint_dir,
                f'{checkpoint_name}_linear_probe_epoch_{epoch+1}.pth'
            )

    # Save final checkpoint
    final_checkpoint = {
        'epoch': epochs - 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'loss': avg_loss,
        'acc': acc
    }
    save_checkpoint(final_checkpoint, checkpoint_dir, f'{checkpoint_name}_linear_probe_final.pth')
    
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


def run_experiments(experiment: str=None):

    print(
        '##############################\n',
        'Running experiments\n',
        '###############################\n'
    )

    epoch_experiment_batch = [
        {'name': 'epochs50', 'epochs': 50},
        {'name': 'epochs100', 'epochs': 200},
        {'name': 'epochs200', 'epochs': 100},
    ]
    
    mask_experiment_batch = [
        {'name': 'mask50', 'mask_ratio': 0.50},
        {'name': 'mask75', 'mask_ratio': 0.75},
        {'name': 'mask90', 'mask_ratio': 0.90}
    ]

    patch_experiment_batch = [
        {'name': 'patch8', 'patch_size': 8},
        {'name': 'patch16', 'patch_size': 16},
        {'name': 'patch32', 'patch_size': 32},
    ]

    mask_patch_batch = [
        {'name': 'mask50', 'mask_ratio': 0.50},
        {'name': 'mask90', 'mask_ratio': 0.90},
        {'name': 'patch8', 'patch_size': 8},
        {'name': 'patch32', 'patch_size': 32},
        {'name': 'mask75', 'mask_ratio': 0.75},
        {'name': 'patch16', 'patch_size': 16}
    ]

    if experiment is not None:
        if experiment == 'epochs':
            batches = [epoch_experiment_batch]
        elif experiment == 'mask ratio':
            batches = [mask_experiment_batch]
        elif experiment == 'patch size':
            batches = [patch_experiment_batch]
        elif experiment == 'mask-patch':
            batches = [mask_patch_batch]
        else:
            raise ValueError('Invalid input. Experiment must be one of the following: \'epochs\', \'mask ratio\', \'patch size\', \'mask-patch\'.')
    else:
        batches = [epoch_experiment_batch, mask_experiment_batch, patch_experiment_batch]
    
    print(batches)
    batch_results = []
    for batch in batches:
        experiment_results = []
        for experiment in batch:
            eval_acc = run_experiments_helper(experiment)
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


def run_experiments_helper(experiment: list[dict]):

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
    
    pretrained_backbone, pretrain_loss = pretrain(
        backbone,
        train_loader,
        NUM_CLASSES,
        epochs=epochs,
        lr=LR,
        device=device,
        checkpoint_dir=CHECKPOINT_DIR,
        checkpoint_freq=CHECKPOINT_FREQ,
        checkpoint_name=f'experiment_{name}',
        resume_from=RESUME_PRETRAIN
    )

    test_image, _ = next(iter(test_loader))
    # visualize_reconstruction(pretrained_backbone, test_image[0], device, save_path=f'reconstruction_{name}.png')

    # Feature extractor
    feature_extractor = FeatureExtractor(pretrained_backbone)
    feature_dim = pretrained_backbone.model.config.hidden_size

    # Train linear probe on train dataset
    linear_probe = LinearProbe(feature_extractor, feature_dim, NUM_CLASSES)
    trained_linear_probe, train_loss = train_linear_probe(
        linear_probe,
        train_loader,
        NUM_CLASSES,
        epochs=epochs,
        lr=LR,
        device=device,
        backbone_requires_grad=False,
        checkpoint_name=f'experiment_{name}',
        checkpoint_dir=CHECKPOINT_DIR
    )

    # Evaluate on test dataset
    eval_acc = evaluate(trained_linear_probe, test_loader, device=device)
    return eval_acc


def save_checkpoint(state, dir, filename):
    """Save a checkpoint to disk."""
    if dir is None:
        return
    os.makedirs(dir, exist_ok=True)
    print('SAVE CHECKPOINT: ', filename)
    filepath = os.path.join(dir, filename)
    torch.save(state, filepath)
    print(f"Saved checkpoint: {filepath}")


def load_checkpoint(filepath, model, optimizer=None, scheduler=None):
    """Load a checkpoint from disk."""
    if not os.path.exists(filepath):
        print(f"Checkpoint not found: {filepath}")
        return None
    
    checkpoint = torch.load(filepath)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    print(f"Loaded checkpoint: {filepath}")
    print(f"Epoch: {checkpoint['epoch']}, Loss: {checkpoint.get('loss', 'N/A')}")
    
    return checkpoint


def eval_from_pretrained_backbone():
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
    backbone = Backbone(from_pretrained=True)
    trained_backbone, pretrain_loss = pretrain(
        backbone,
        train_loader,
        NUM_CLASSES,
        epochs=EPOCHS,
        lr=LR,
        device=device,
        checkpoint_dir=CHECKPOINT_DIR,
        checkpoint_freq=CHECKPOINT_FREQ,
        resume_from=RESUME_PRETRAIN
    )

    test_image, _ = next(iter(test_loader))
    # visualize_reconstruction(trained_backbone, test_image[0], device)
    # #####################
        

    # Feature extractor
    feature_extractor = FeatureExtractor(trained_backbone)
    feature_dim = trained_backbone.model.config.hidden_size

    # Train linear probe on train dataset
    linear_probe = LinearProbe(feature_extractor, feature_dim, NUM_CLASSES)
    trained_linear_probe, train_loss = train_linear_probe(
        linear_probe,
        train_loader,
        NUM_CLASSES,
        epochs=EPOCHS,
        lr=LR,
        device=device,
        backbone_requires_grad=False,
        checkpoint_dir=CHECKPOINT_DIR,
        checkpoint_freq=CHECKPOINT_FREQ,
        resume_from=RESUME_TRAIN ## TODO: LINEAR PROBE RESUME FROM
    )

    # Evaluate on test dataset
    eval_acc = evaluate(trained_linear_probe, test_loader, device=device)

    # Print accuracy
    print("Pretraining Loss: \t", pretrain_loss)
    print("Training Loss: \t", train_loss)
    print("Evaluation Accuracy: \t", eval_acc)


def visualize_reconstruction(model, image, device, save_path='reconstruction.png'):
    """Simpler version using model's unpatchify"""
    import matplotlib.pyplot as plt
    
    model.eval()
    with torch.no_grad():
        if image.dim() == 3:
            image = image.unsqueeze(0)
        image = image.to(device)
        
        # Get outputs
        outputs = model.model(pixel_values=image)
        
        # Use model's unpatchify method to convert patches back to image
        reconstructed = model.model.unpatchify(outputs.logits)
        
        # Denormalize
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)
        
        image_denorm = torch.clamp(image * std + mean, 0, 1)
        reconstructed_denorm = torch.clamp(reconstructed * std + mean, 0, 1)
        
        # Plot
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        
        axes[0].imshow(image_denorm[0].cpu().permute(1, 2, 0).numpy())
        axes[0].set_title('Original')
        axes[0].axis('off')
        
        axes[1].imshow(reconstructed_denorm[0].cpu().permute(1, 2, 0).numpy())
        axes[1].set_title('Reconstructed')
        axes[1].axis('off')
        
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved to {save_path}")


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
        decoder_intermediate_size=DECODER_INTERMEDIATE_SIZE,
    )
    pretrained_backbone, pretrain_loss = pretrain(
        backbone,
        train_loader,
        NUM_CLASSES,
        epochs=EPOCHS,
        lr=LR,
        device=device,
        checkpoint_dir=CHECKPOINT_DIR,
        checkpoint_freq=CHECKPOINT_FREQ,
        resume_from=RESUME_PRETRAIN
    )

    # torch.save(backbone.state_dict(), 'backbone_pretrained_SAFETYNET.pth')


    test_image, _ = next(iter(test_loader))
    # visualize_reconstruction(pretrained_backbone, test_image[0], device)

    # Feature extractor
    feature_extractor = FeatureExtractor(pretrained_backbone)
    feature_dim = pretrained_backbone.model.config.hidden_size

    # Train linear probe on train dataset
    linear_probe = LinearProbe(feature_extractor, feature_dim, NUM_CLASSES)
    trained_linear_probe, train_loss = train_linear_probe(
        linear_probe,
        train_loader,
        NUM_CLASSES,
        epochs=EPOCHS,
        lr=LR,
        device=device,
        backbone_requires_grad=False,
        checkpoint_dir=CHECKPOINT_DIR,
        checkpoint_freq=CHECKPOINT_FREQ,
        resume_from=RESUME_TRAIN ## TODO: LINEAR PROBE RESUME FROM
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
    # run_experiments(experiment='mask ratio')

    ## Run epochs experiment
    # run_experiments(experiment='epochs')

    ## Run patch size experiment
    # run_experiments(experiment='patch size')

    ## Run all experiments
    # for experiment in ['epochs', 'mask ratio', 'patch size']:
    #     run_experiments(experiment=experiment)

    