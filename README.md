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