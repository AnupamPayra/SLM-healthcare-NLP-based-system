# Model configuration
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
LARGE_BASELINE_MODEL = "Qwen/Qwen2.5-7B-Instruct"


# Infrastructure configuration
TARGET_MAX_GPU_VRAM_GB = 8

# Reproducibility
RANDOM_SEED = 42


# Datasets
MEDAL_TRAIN_SAMPLES = 8000
MEDAL_TEST_SAMPLES = 500 # which means 1 correct prediction increases accuracy by (1/500)*100 = 0.2%
MEDAL_VALID_SAMPLES = 500 # which means 1 correct prediction increases accuracy by (1/500)*100 = 0.2%


# Thresholds for evaluation metrics
DEDUP_THRESHOLD = 0.85  #is a similarity threshold used to identify duplicate or almost-duplicate text.
MAX_SEQ_LEN = 512 # maximum number of tokens for process a single input.


# Training configuration
BATCH_SIZE = 4 # maximum number of samples processed before the model's internal parameters are updated.
GRAD_ACCUM_STEPS = 4 # it collects gradients from 4 mini-batches and then performs one update of the model's parameters.
NUM_EPOCHS = 2 # The model will go through the entire training dataset 2 times.
LEARNING_RATE = 2e-4 # how much the model updates its trainable weights during training.

# LoRA configuration
LORA_R = 16
LORA_ALPHA = 32 # It controls the strength of LoRA's updates
LORA_DROPOUT = 0.05 # Dropout randomly ignores 5% of adapter signals during training. (reducing Overfitting)