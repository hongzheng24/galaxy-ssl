## TODO:
- Check tests. Understand outputs. Test functions.
- What does device do?
- What does model.to(device) do?
- Schedular?
- Run on Oscar
- Test backbone is not trained


####### Logs ############


####### Hyperparameters 1 ###########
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