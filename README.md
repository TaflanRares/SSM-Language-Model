# Character-Level State Space Model (SSM)

A simple character-level language model built with PyTorch and trained on CPU using the [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories).

The model predicts the next character based on the previous context and can generate text from a given prompt.

## Project Structure

```text
.
├── ssm_char.py       # SSM model, training and text generation
├── gen_stats.py      # Generated text statistics
├── data/             # TinyStories dataset
└── ckpt.pt           # Trained model checkpoint
```

## Requirements

```bash
pip install torch numpy
```

## Usage

**Train the model:**

```bash
python ssm_char.py
```

**Generate text:**

```bash
python ssm_char.py --prompt "Once upon a time"
```

**Generate text and calculate statistics:**

```bash
python ssm_char.py --prompt "Once upon a time" | python gen_stats.py
```

## Configuration

Model parameters can be adjusted directly in `ssm_char.py`:

| Parameter | Default | Description |
|---|---:|---|
| `D` | 64 | Model width |
| `N` | 16 | State size |
| `L` | 2 | Number of layers |
| `T` | 128 | Context length |
| `BS` | 32 | Batch size |
| `LR` | 0.003 | Learning rate |
