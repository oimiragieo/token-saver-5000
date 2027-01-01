#!/usr/bin/env python3
"""
One semantic graph for documentation and source code.

The example ingests two Markdown documents and two Python files into a single project, prints
the project summary and searches across content types: documentation to code and code to
documentation.

Run from the repository root:

    python examples/multimodal_example.py

``MultiModalCompressor`` is experimental. It also accepts ``image`` items when CLIP and Pillow
are installed, but CLIP vectors (512 dimensions) cannot share a graph with the default text
model (384 dimensions). This example therefore uses text and code only.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.multimodal_compressor import MultiModalCompressor
from src.token_estimation import TokenEstimator

PROJECT_ID = "nn_project"

CONTENT_ITEMS = [
    {
        "type": "text",
        "content": """
# Neural Network Project

This project implements a neural network for image classification.

## Features
- Modular architecture
- PyTorch backend
- Training utilities
- Visualization tools
""",
        "metadata": {"file": "README.md"},
    },
    {
        "type": "code",
        "content": '''
def train_model(model, train_loader, optimizer, epochs=10):
    """
    Train neural network model.

    Args:
        model: PyTorch model
        train_loader: DataLoader for training data
        optimizer: Optimizer (e.g., Adam, SGD)
        epochs: Number of training epochs

    Returns:
        Trained model
    """
    for epoch in range(epochs):
        model.train()
        for data, target in train_loader:
            optimizer.zero_grad()
            loss = F.cross_entropy(model(data), target)
            loss.backward()
            optimizer.step()

    return model
''',
        "metadata": {"file": "train.py"},
    },
    {
        "type": "code",
        "content": '''
class ConvNet(nn.Module):
    """Convolutional Neural Network for image classification"""

    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)
        self.fc1 = nn.Linear(64 * 6 * 6, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.relu(self.fc1(x.view(-1, 64 * 6 * 6)))
        return self.fc2(x)
''',
        "metadata": {"file": "model.py"},
    },
    {
        "type": "text",
        "content": """
## Operations Guide

Store checkpoints on a persistent volume. Run the evaluation job after each training run and
record the configuration, the data set version and the resulting metrics.
""",
        "metadata": {"file": "OPERATIONS.md"},
    },
]


def print_section(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}")


def print_matches(compressor: MultiModalCompressor, query: str, source: str, target: str) -> None:
    print(f"Query ({source} to {target}): {query}")
    matches = compressor.search_cross_modal(
        query=query,
        query_type=source,
        project_id=PROJECT_ID,
        filter_modality=target,
        top_k=2,
    )
    for node_id, score, _ in matches:
        node = compressor.get_node_content(node_id)
        print(f"  {node['metadata']['file']} (score {score:.3f})")


def main() -> int:
    compressor = MultiModalCompressor(use_clip_for_images=False)

    print_section("1. Ingest the project")
    stats = compressor.ingest_mixed_content(
        content_items=CONTENT_ITEMS,
        project_id=PROJECT_ID,
        similarity_threshold=0.65,
    )
    for name, value in stats.items():
        print(f"{name}: {value}")

    print_section("2. Read the project summary")
    summary = compressor.generate_multimodal_summary(PROJECT_ID)
    print(summary)

    print_section("3. Search across content types")
    print_matches(compressor, "how to train the neural network", "text", "code")
    print_matches(compressor, "class ConvNet(nn.Module):", "code", "text")

    print_section("4. Token counts")
    estimator = TokenEstimator()
    original = sum(estimator.count_tokens(item["content"]) for item in CONTENT_ITEMS)
    print(f"All content: {original:,}")
    print(f"Summary:     {estimator.count_tokens(summary):,}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
