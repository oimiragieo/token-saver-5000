#!/usr/bin/env python3
"""
Structural compression of Python source code.

The example ingests a module, prints its skeleton (imports, signatures and docstrings), searches
it by meaning, retrieves one function and compares token counts.

Run from the repository root:

    python examples/code_compression_example.py

Search uses ``microsoft/codebert-base`` when the model can be downloaded and the default text
model otherwise. The sample module is parsed but not executed.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.code_compressor import CodeSemanticCompressor
from src.token_estimation import TokenEstimator

FILE_ID = "nn_trainer"

SAMPLE_MODULE = '''
"""
Neural Network Training Module

This module provides utilities for training deep learning models.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

class NeuralNetwork(nn.Module):
    """
    A simple feedforward neural network.

    Args:
        input_size: Number of input features
        hidden_size: Number of hidden units
        output_size: Number of output classes
    """

    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        """Forward pass through the network"""
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

def create_data_loader(dataset, batch_size=32, shuffle=True):
    """
    Create a PyTorch DataLoader.

    Args:
        dataset: PyTorch Dataset
        batch_size: Batch size for training
        shuffle: Whether to shuffle data

    Returns:
        DataLoader instance
    """
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

def train_epoch(model, dataloader, criterion, optimizer):
    """
    Train model for one epoch.

    Args:
        model: PyTorch model
        dataloader: Training data loader
        criterion: Loss function
        optimizer: Optimizer

    Returns:
        Average loss for the epoch
    """
    model.train()
    total_loss = 0.0

    for batch_idx, (data, target) in enumerate(dataloader):
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(dataloader)

def evaluate_model(model, dataloader, criterion):
    """
    Evaluate model on validation/test set.

    Args:
        model: PyTorch model
        dataloader: Evaluation data loader
        criterion: Loss function

    Returns:
        Tuple of (average_loss, accuracy)
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in dataloader:
            output = model(data)
            loss = criterion(output, target)
            total_loss += loss.item()

            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()

    accuracy = 100 * correct / total
    return total_loss / len(dataloader), accuracy

class Trainer:
    """
    Model trainer with early stopping and checkpointing.
    """

    def __init__(self, model, train_loader, val_loader, optimizer, criterion):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.criterion = criterion
        self.best_val_loss = float('inf')

    def train(self, epochs=10, patience=3):
        """
        Train model with early stopping.

        Args:
            epochs: Number of epochs
            patience: Early stopping patience

        Returns:
            Training history
        """
        history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
        patience_counter = 0

        for epoch in range(epochs):
            # Train
            train_loss = train_epoch(
                self.model, self.train_loader,
                self.criterion, self.optimizer
            )

            # Evaluate
            val_loss, val_acc = evaluate_model(
                self.model, self.val_loader, self.criterion
            )

            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)

            print(f"Epoch {epoch+1}: Train Loss = {train_loss:.4f}, "
                  f"Val Loss = {val_loss:.4f}, Val Acc = {val_acc:.2f}%")

            # Early stopping
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                patience_counter = 0
                self.save_checkpoint("best_model.pt")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print("Early stopping triggered")
                    break

        return history

    def save_checkpoint(self, path):
        """Save model checkpoint"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
'''


def print_section(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}")


def main() -> int:
    compressor = CodeSemanticCompressor()

    print_section("1. Ingest the module")
    stats = compressor.ingest_code_file(
        code=SAMPLE_MODULE, file_id=FILE_ID, filepath=f"{FILE_ID}.py"
    )
    print(f"Chunks: {stats['total_chunks']}")
    for chunk_type, count in stats["chunk_types"].items():
        print(f"  {chunk_type}: {count}")
    print(f"Graph: {stats['graph_nodes']} nodes, {stats['graph_edges']} edges")

    print_section("2. Read the skeleton")
    skeleton = compressor.generate_code_skeleton(FILE_ID, show_top_n=5)
    print(skeleton)

    print_section("3. Search the code")
    for query in ("How do I train the model?", "How do I evaluate accuracy?"):
        print(f"Query: {query}")
        for chunk_id, score in compressor.search_code(query, FILE_ID, top_k=2):
            chunk = compressor.chunks[chunk_id]
            print(
                f"  {chunk_id} ({chunk.chunk_type}, lines {chunk.start_line}-{chunk.end_line}, "
                f"score {score:.3f})"
            )

    print_section("4. Retrieve one function")
    function = compressor.get_code_chunk(f"{FILE_ID}::train_epoch")
    print(function)

    print_section("5. Token counts")
    estimator = TokenEstimator()
    original = estimator.count_tokens(SAMPLE_MODULE)
    skeleton_only = estimator.count_tokens(skeleton)
    with_function = skeleton_only + estimator.count_tokens(function)
    print(f"Original module:           {original:,}")
    print(
        f"Skeleton:                  {skeleton_only:,} ({1 - skeleton_only / original:.1%} fewer)"
    )
    print(
        f"Skeleton and one function: {with_function:,} ({1 - with_function / original:.1%} fewer)"
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
