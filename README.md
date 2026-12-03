This is an end-to-end pipeline to pre-train and fine-tune a Vision Transformer Model Autoencoder (ViTMAE) and frozen feature linear probe extractor architecture to improve and evaluate astronomical image classification performance for 10 galaxy morphology classes (e.g., spiral, elliptical, merging, disturbed).

# Documentation
Please see <galaxy-ssl-docs.pdf> for formal documentation.

# File Guide
1.  Set up the environment according to env.yml.
    To create a conda environment with the configurations, run:

    `conda env create -f env.yml`

    However, this may not work. In that case, manually
    install the requirements.

2.  Run `main.py`. This script pre-trains the vision
    backbone, trains linear probe, and calculates
    evaluation accuracy on the baseline hyperparameters.
    The hyperparamters can be adjusted at the top of `main.py`.

3.  To run experiments, uncomment the corresponding
    lines in the main line and run `main.py` again.


# More Project Technical Details
- Data Engineering: Preprocessed 20k+ astronomical images using HuggingFace Datasets API. Designed data transformation pipeline to handle unique challenges of space imagery (dark backgrounds, varying brightness, image noise).
- Self-Supervised Fine-Tuning: Fine-tuned a ViTMAE model on galaxy dataset and trained a linear probe on the model’s frozen features to assess learned feature representation, achieving final accuracy ~5x and ~56.0 standard deviations above the random-guessing baseline.
- Model Optimization: Conducted systematic ablation studies across mask ratios, network initialization strategies, normalization techniques, and image transformations. Identified optimal configurations yielding ~25% improvement in accuracy.
- Technical Implementation: Built end-to-end training pipeline in PyTorch with 1,000+ lines of code. Leveraged distributed computing on Oscar cluster with GPU acceleration; integrated HuggingFace Transformers library for model architecture.
