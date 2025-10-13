import unittest
import os
import torch
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as tfm
from torchvision.datasets import ImageFolder
from torchvision.datasets import FakeData
from transformers import ViTMAEModel, ViTMAEConfig
from datasets import load_dataset
from main import (
    Backbone,
    LinearProbe,
    FeatureExtractor,
    get_dataloaders,
    pretrain,
    train_linear_probe,
    evaluate
)
from timm.models.layers import trunc_normal_

# Hyperparameters
BATCH_SIZE = 128
EPOCHS = 1
LR = 1e-4
NUM_CLASSES = 10
DATA_DIR = "matthieulel/galaxy10_decals"

MASK_RATIO = 0.75
PATCH_SIZE = 16

CHECKPOINT_DIR = './' #'/Users/reggiezheng/Computer-Science/cs2952X/homework-1/galaxy_ssl/checkpoints' #
CHECKPOINT_FREQ = 1
CHECKPOINT_NAME = 'test'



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
            device=device,
            checkpoint_freq=1,
            checkpoint_dir=CHECKPOINT_DIR,
            checkpoint_name=CHECKPOINT_NAME
        )

    #     # print(pretrained_backbone)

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
            checkpoint_freq=1,
            checkpoint_dir=CHECKPOINT_DIR,
            checkpoint_name=CHECKPOINT_NAME
            
        )
        # print(trained_linear_probe)

    def test_evaluate(self) -> None:
        pass

    def test_get_dataloaders(self) -> None:
        """
        Test get_dataloaders function. Galaxy dataset
        has 17739 examples, 15962 train examples and
        1774 test examples.
        """

        train_loader, test_loader = get_dataloaders(DATA_DIR)
        self.assertEqual(len(train_loader.dataset), 15962)
        self.assertEqual(len(test_loader.dataset), 1774)
        self.assertEqual(len(train_loader.dataset) + len(test_loader.dataset), 17736)

    def test_backbone_not_trained(self) -> None:
        """
        Test if backbone is trained on galaxy dataset.
        Results should be random.
        """
        # train_loader, test_loader = get_dataloaders(DATA_DIR)
        # random_backbone = Backbone()  # Random initialization
        # random_extractor = FeatureExtractor(random_backbone)
        # random_probe = LinearProbe(random_extractor, NUM_CLASSES)
        # random_probe, _ = train_linear_probe(
        #     random_probe,
        #     train_loader,
        #     epochs=1,  # Fewer epochs for baseline
        #     lr=LR,
        #     device=device
        # )
        # random_acc = evaluate(random_probe, test_loader, device=device)
        # print(f"Random Features Accuracy: {random_acc:.4f}")
        # # print(f"Improvement from pretraining: {(eval_acc - random_acc)*100:.2f}%")

        pass

    def test_linear_probe_not_trained(self) -> None:
        # #######################################
        # print("\n=== Random Baseline ===")
        # random_backbone = Backbone()  # Random initialization
        # random_extractor = FeatureExtractor(random_backbone)
        # random_probe = LinearProbe(random_extractor, NUM_CLASSES)
        # random_probe, _ = train_linear_probe(
        #     random_probe,
        #     train_loader,
        #     epochs=50,  # Fewer epochs for baseline
        #     lr=LR,
        #     device=device
        # )
        # random_acc = evaluate(random_probe, test_loader, device=device)
        # print(f"Random Features Accuracy: {random_acc:.4f}")
        # print(f"Improvement from pretraining: {(eval_acc - random_acc)*100:.2f}%")
        pass


    def test_pipeline_small_dataset(self) -> None:
        """
        Test pretraining, training, and evaluation pipeline
        on a small subset of the dataset.
        """

        k = 10
        dataset = load_dataset(DATA_DIR)
        subset = dataset['train'].select(range(k))

        subset_transform = tfm.Compose([
            tfm.RandomResizedCrop(224),
            tfm.RandomHorizontalFlip(),
            tfm.ToTensor(),
            tfm.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # Custom collate function that handles PIL images
        def collate_fn_subset(batch):
            # Convert PIL images to tensors
            if isinstance(batch[0], dict):
                images = [subset_transform(item['image']) for item in batch]
                labels = [item['label'] for item in batch]
            else:
                images = [subset_transform(item[0]) for item in batch]
                labels = [item[1] for item in batch]

            images = torch.stack(images)
            labels = torch.tensor(labels)
            return images, labels

        subset_loader = DataLoader(
            subset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            collate_fn=collate_fn_subset,
            pin_memory=True
        )
        
        backbone = Backbone(NUM_CLASSES)
        backbone, pretrain_loss = pretrain(
                backbone,
                subset_loader,
                NUM_CLASSES,
                epochs=2,
                lr=LR,
                device=device,
                checkpoint_freq=1,
                checkpoint_dir=CHECKPOINT_DIR,
                checkpoint_name=CHECKPOINT_NAME
        )

        # Feature extractor
        feature_extractor = FeatureExtractor(backbone)
        feature_dim = backbone.model.config.hidden_size

        # Train linear probe on train dataset
        linear_probe = LinearProbe(feature_extractor, feature_dim, NUM_CLASSES)
        trained_linear_probe, train_loss = train_linear_probe(
            linear_probe,
            subset_loader,
            NUM_CLASSES,
            epochs=2,
            lr=LR,
            device=device,
            backbone_requires_grad=False,
            checkpoint_freq=1,
            checkpoint_dir=CHECKPOINT_DIR,
            checkpoint_name=CHECKPOINT_NAME
        )

        # Evaluate on test dataset
        eval_acc = evaluate(trained_linear_probe, subset_loader, device=device)

        # Print accuracy
        print("Pretraining Loss: \t", pretrain_loss)
        print("Training Loss: \t", train_loss)
        print("Evaluation Accuracy: \t", eval_acc)

        print('======Testing checkpoints: attempting to resume at epoch 2=========')
        RESUME_PRETRAIN = '/Users/reggiezheng/Computer-Science/cs2952X/homework-1/galaxy_ssl/checkpoints/pretrain_epoch_2.pth'
        RESUME_TRAIN = '/Users/reggiezheng/Computer-Science/cs2952X/homework-1/galaxy_ssl/checkpoints/pretrain_epoch_2.pth'


        backbone = Backbone(NUM_CLASSES)
        backbone, pretrain_loss = pretrain(
                backbone,
                subset_loader,
                NUM_CLASSES,
                epochs=4,
                lr=LR,
                device=device,
                checkpoint_freq=1,
                resume_from=RESUME_PRETRAIN,
                checkpoint_dir=CHECKPOINT_DIR,
                checkpoint_name=CHECKPOINT_NAME
        )

        # Feature extractor
        feature_extractor = FeatureExtractor(backbone)
        feature_dim = backbone.model.config.hidden_size

        # Train linear probe on train dataset
        linear_probe = LinearProbe(feature_extractor, feature_dim, NUM_CLASSES)
        trained_linear_probe, train_loss = train_linear_probe(
            linear_probe,
            subset_loader,
            NUM_CLASSES,
            epochs=4,
            lr=LR,
            device=device,
            backbone_requires_grad=False,
            checkpoint_freq=1,
            resume_from=RESUME_TRAIN,
            checkpoint_dir=CHECKPOINT_DIR,
            checkpoint_name=CHECKPOINT_NAME
        )

        # Evaluate on test dataset
        eval_acc = evaluate(trained_linear_probe, subset_loader, device=device)

        # Print accuracy
        print("Pretraining Loss: \t", pretrain_loss)
        print("Training Loss: \t", train_loss)
        print("Evaluation Accuracy: \t", eval_acc)

    # def test_experiments_small_dataset(self) -> None:
    #     k = 10
    #     dataset = load_dataset(DATA_DIR)
    #     subset = dataset['train'].select(range(k))

    #     subset_transform = tfm.Compose([
    #         tfm.RandomResizedCrop(224),
    #         tfm.RandomHorizontalFlip(),
    #         tfm.ToTensor(),
    #         tfm.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    #     ])

    #     # Custom collate function that handles PIL images
    #     def collate_fn_subset(batch):
    #         # Convert PIL images to tensors
    #         if isinstance(batch[0], dict):
    #             images = [subset_transform(item['image']) for item in batch]
    #             labels = [item['label'] for item in batch]
    #         else:
    #             images = [subset_transform(item[0]) for item in batch]
    #             labels = [item[1] for item in batch]

    #         images = torch.stack(images)
    #         labels = torch.tensor(labels)
    #         return images, labels

    #     subset_loader = DataLoader(
    #         subset,
    #         batch_size=BATCH_SIZE,
    #         shuffle=True,
    #         num_workers=0,
    #         collate_fn=collate_fn_subset,
    #         pin_memory=True
    #     )

    #     ########
    #     experiment = {'name': 'mask50', 'mask ratio': 50}
    #     name = experiment.get('name', 'Unknown Test')

    #     print(f"\n{'='*70}")
    #     print(f"RUNNING: {name}")
    #     print(f"{'='*70}")
    #     print(f"Experiment: {experiment}")

    #     mask_ratio = experiment.get('mask_ratio', MASK_RATIO)
    #     epochs = experiment.get('epochs', EPOCHS)
    #     patch_size = experiment.get('patch_size', PATCH_SIZE)

    #     device = "cuda" if torch.cuda.is_available() else "cpu"

    #     # Get dataloaders
    #     train_loader, test_loader = get_dataloaders(DATA_DIR, batch_size=BATCH_SIZE)

    #     # Get backbone
    #     # Pretrain backbone on train dataset
    #     backbone = Backbone(
    #         patch_size=patch_size,
    #         mask_ratio=mask_ratio
    #     )
        
    #     backbone, pretrain_loss = pretrain(
    #         backbone,
    #         subset_loader,
    #         NUM_CLASSES,
    #         epochs=epochs,
    #         lr=LR,
    #         device=device,
    #         checkpoint_dir=CHECKPOINT_DIR,
    #         checkpoint_freq=CHECKPOINT_FREQ,
    #         checkpoint_name=f'experiment_{name}',
    #     )

    #     # Feature extractor
    #     feature_extractor = FeatureExtractor(backbone)
    #     feature_dim = backbone.model.config.hidden_size

    #     # Train linear probe on train dataset
    #     linear_probe = LinearProbe(feature_extractor, feature_dim, NUM_CLASSES)
    #     trained_linear_probe, train_loss = train_linear_probe(
    #         linear_probe,
    #         subset_loader,
    #         NUM_CLASSES,
    #         epochs=epochs,
    #         lr=LR,
    #         device=device,
    #         backbone_requires_grad=False,
    #         checkpoint_name=f'experiment_{name}',
    #         checkpoint_dir=CHECKPOINT_DIR
    #     )

    #     # Evaluate on test dataset
    #     eval_acc = evaluate(trained_linear_probe, subset_loader)
    #     pass

        
if __name__ == '__main__':

    device = "cuda" if torch.cuda.is_available() else "cpu"
    transform = tfm.Compose([
        tfm.Resize((224, 224)),
        tfm.ToTensor(),
    ])
    dummy_dataset = FakeData(size=16, image_size=(3, 224, 224), num_classes=NUM_CLASSES, transform=transform)
    dummy_loader = DataLoader(dummy_dataset, batch_size=4)

    unittest.main()
