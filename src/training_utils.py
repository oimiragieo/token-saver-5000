"""Training loop for the SCAR modules.

Trains the learnable semantic compressor and the semantic alignment module with the loss functions
of the SCAR paper. The server does not use this module. It requires PyTorch and tqdm.
"""

import logging
from typing import Any

import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from dataclasses import asdict, dataclass
from tqdm import tqdm

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Settings for SCAR training."""

    batch_size: int = 32
    learning_rate: float = 1e-4
    num_epochs: int = 10
    weight_decay: float = 1e-5

    # Loss weights
    preservation_weight: float = 1.0  # Weight of L_pres (Eq. 4)
    alignment_weight: float = 0.5  # Weight of L_align (Eq. 8)

    warmup_epochs: int = 2  # Stored but has no effect
    scheduler_type: str = "cosine"  # "cosine" or "step"

    log_interval: int = 10
    eval_interval: int = 100  # Stored but has no effect. The evaluation follows each epoch

    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class SemanticCompressionDataset(Dataset):
    """Embeddings for training the compressor.

    Each embedding is both the input and the reconstruction target.
    """

    def __init__(self, embeddings: np.ndarray, chunk_texts: list[str] | None = None):
        """Store the embeddings as a tensor.

        Args:
            embeddings: Document embeddings [N, embedding_dim]
            chunk_texts: Texts of the chunks, which the training does not use
        """
        self.embeddings = torch.from_numpy(embeddings).float()
        self.chunk_texts = chunk_texts

    def __len__(self) -> int:
        return len(self.embeddings)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "embedding": self.embeddings[idx],
            "target": self.embeddings[idx],
        }


class AlignmentDataset(Dataset):
    """Triplets of a query, a relevant and an irrelevant document for the alignment module."""

    def __init__(
        self,
        query_embeddings: np.ndarray,
        positive_embeddings: np.ndarray,
        negative_embeddings: np.ndarray,
    ):
        """Store the embeddings as tensors. Equal row numbers belong to the same triplet.

        Args:
            query_embeddings: Embeddings of the queries [N, dim]
            positive_embeddings: Embeddings of the relevant documents [N, dim]
            negative_embeddings: Embeddings of the irrelevant documents [N, dim]
        """
        self.queries = torch.from_numpy(query_embeddings).float()
        self.positives = torch.from_numpy(positive_embeddings).float()
        self.negatives = torch.from_numpy(negative_embeddings).float()

    def __len__(self) -> int:
        return len(self.queries)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "query": self.queries[idx],
            "positive": self.positives[idx],
            "negative": self.negatives[idx],
        }


class SCARTrainer:
    """Trains a SCAR module.

    The loss functions of the paper are:

    - Preservation (Eq. 4): L_pres = ||Fs - Uk(Fc)||^2
    - Alignment (Eq. 8): L_align = ||Hs - Pt||^2
    """

    def __init__(
        self,
        model: Any,
        config: TrainingConfig,
        model_type: str = "compressor",
    ):
        """Move the module to the device and create the optimizer.

        Args:
            model: SCAR module to train
            config: Settings of the training
            model_type: "compressor" or "alignment". The value is stored but has no effect.
        """
        self.model = model.to(config.device)
        self.config = config
        self.model_type = model_type
        self.device = config.device

        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        self.scheduler: optim.lr_scheduler.LRScheduler | None = None  # Set when training starts

        self.global_step = 0
        self.current_epoch = 0
        self.best_loss = float("inf")

        self.train_losses: list[float] = []
        self.eval_losses: list[float] = []

    def _setup_scheduler(self, num_training_steps: int):
        """Create the learning rate scheduler."""
        if self.config.scheduler_type == "cosine":
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=num_training_steps
            )
        elif self.config.scheduler_type == "step":
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer, step_size=max(1, num_training_steps // 3), gamma=0.1
            )

    def train_compressor(
        self,
        train_dataset: SemanticCompressionDataset,
        eval_dataset: SemanticCompressionDataset | None = None,
    ) -> dict[str, list[float]]:
        """Train the learnable semantic compressor with the preservation loss (Eq. 4).

        Args:
            train_dataset: Embeddings for the training
            eval_dataset: Optional embeddings for an evaluation after each epoch

        Returns:
            ``train_losses`` with one value per step and ``eval_losses`` with one value per epoch
        """
        logger.info("Training the semantic compressor")

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=0,
        )

        num_training_steps = len(train_loader) * self.config.num_epochs
        self._setup_scheduler(num_training_steps)

        for epoch in range(self.config.num_epochs):
            self.current_epoch = epoch
            epoch_loss = self._train_compressor_epoch(train_loader)

            logger.info(f"Epoch {epoch+1}/{self.config.num_epochs}, mean loss: {epoch_loss:.6f}")

            if eval_dataset is not None:
                eval_loss = self._evaluate_compressor(eval_dataset)
                logger.info(f"Evaluation loss: {eval_loss:.6f}")
                self.eval_losses.append(eval_loss)

                if eval_loss < self.best_loss:
                    self.best_loss = eval_loss
                    logger.info(f"Lowest evaluation loss so far: {eval_loss:.6f}")

        return {"train_losses": self.train_losses, "eval_losses": self.eval_losses}

    def _train_compressor_epoch(self, train_loader: DataLoader) -> float:
        """Train the compressor for one epoch and return the mean loss."""
        self.model.train()
        epoch_losses = []

        pbar = tqdm(train_loader, desc=f"Epoch {self.current_epoch+1}")
        for batch_idx, batch in enumerate(pbar):
            embeddings = batch["embedding"].to(self.device)
            targets = batch["target"].to(self.device)

            compressed, reconstructed = self.model(embeddings, return_reconstruction=True)

            # Preservation loss (Eq. 4)
            loss = self.model.compute_preservation_loss(targets, reconstructed)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            if self.scheduler is not None:
                self.scheduler.step()

            epoch_losses.append(loss.item())
            self.train_losses.append(loss.item())
            self.global_step += 1

            if batch_idx % self.config.log_interval == 0:
                pbar.set_postfix({"loss": f"{loss.item():.6f}"})

        return np.mean(epoch_losses)

    def _evaluate_compressor(self, eval_dataset: SemanticCompressionDataset) -> float:
        """Return the mean loss of the compressor on an evaluation dataset."""
        self.model.eval()
        eval_loader = DataLoader(eval_dataset, batch_size=self.config.batch_size, shuffle=False)

        eval_losses = []
        with torch.no_grad():
            for batch in eval_loader:
                embeddings = batch["embedding"].to(self.device)
                targets = batch["target"].to(self.device)

                compressed, reconstructed = self.model(embeddings, return_reconstruction=True)

                loss = self.model.compute_preservation_loss(targets, reconstructed)
                eval_losses.append(loss.item())

        return np.mean(eval_losses)

    def train_alignment(
        self,
        train_dataset: AlignmentDataset,
        eval_dataset: AlignmentDataset | None = None,
    ) -> dict[str, list[float]]:
        """Train the semantic alignment module.

        The training reduces the alignment loss (Eq. 8) of relevant documents compared with that of
        irrelevant ones.

        Args:
            train_dataset: Triplets for the training
            eval_dataset: Optional triplets for an evaluation after each epoch

        Returns:
            ``train_losses`` with one value per step and ``eval_losses`` with one value per epoch
        """
        logger.info("Training the semantic alignment module")

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=0,
        )

        num_training_steps = len(train_loader) * self.config.num_epochs
        self._setup_scheduler(num_training_steps)

        for epoch in range(self.config.num_epochs):
            self.current_epoch = epoch
            epoch_loss = self._train_alignment_epoch(train_loader)

            logger.info(f"Epoch {epoch+1}/{self.config.num_epochs}, mean loss: {epoch_loss:.6f}")

            if eval_dataset is not None:
                eval_loss = self._evaluate_alignment(eval_dataset)
                logger.info(f"Evaluation loss: {eval_loss:.6f}")
                self.eval_losses.append(eval_loss)

                if eval_loss < self.best_loss:
                    self.best_loss = eval_loss
                    logger.info(f"Lowest evaluation loss so far: {eval_loss:.6f}")

        return {"train_losses": self.train_losses, "eval_losses": self.eval_losses}

    def _train_alignment_epoch(self, train_loader: DataLoader) -> float:
        """Train the alignment module for one epoch and return the mean loss."""
        self.model.train()
        epoch_losses = []

        pbar = tqdm(train_loader, desc=f"Epoch {self.current_epoch+1}")
        for batch_idx, batch in enumerate(pbar):
            queries = batch["query"].to(self.device)
            positives = batch["positive"].to(self.device)
            negatives = batch["negative"].to(self.device)

            pos_loss, _ = self.model(queries, positives, use_projection=True)

            neg_loss, _ = self.model(queries, negatives, use_projection=True)

            # Triplet loss: relevant documents must align better than irrelevant ones by the margin.
            margin = 0.5
            loss = torch.relu(pos_loss - neg_loss + margin).mean()

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            if self.scheduler is not None:
                self.scheduler.step()

            epoch_losses.append(loss.item())
            self.train_losses.append(loss.item())
            self.global_step += 1

            if batch_idx % self.config.log_interval == 0:
                pbar.set_postfix({"loss": f"{loss.item():.6f}"})

        return np.mean(epoch_losses)

    def _evaluate_alignment(self, eval_dataset: AlignmentDataset) -> float:
        """Return the mean loss of the alignment module on an evaluation dataset."""
        self.model.eval()
        eval_loader = DataLoader(eval_dataset, batch_size=self.config.batch_size, shuffle=False)

        eval_losses = []
        with torch.no_grad():
            for batch in eval_loader:
                queries = batch["query"].to(self.device)
                positives = batch["positive"].to(self.device)
                negatives = batch["negative"].to(self.device)

                pos_loss, _ = self.model(queries, positives, use_projection=True)
                neg_loss, _ = self.model(queries, negatives, use_projection=True)

                margin = 0.5
                loss = torch.relu(pos_loss - neg_loss + margin).mean()
                eval_losses.append(loss.item())

        return np.mean(eval_losses)

    def save_checkpoint(self, filepath: str):
        """Save the model and the training state."""
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": (self.scheduler.state_dict() if self.scheduler else None),
            "global_step": self.global_step,
            "current_epoch": self.current_epoch,
            # load_checkpoint accepts only tensors and basic types.
            "best_loss": float(self.best_loss),
            "config": asdict(self.config),
        }
        torch.save(checkpoint, filepath)
        logger.info(f"Checkpoint saved to {filepath}")

    def load_checkpoint(self, filepath: str):
        """Load the model and the training state. The loss histories are not part of a checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if checkpoint["scheduler_state_dict"] is not None and self.scheduler is not None:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        self.global_step = checkpoint["global_step"]
        self.current_epoch = checkpoint["current_epoch"]
        self.best_loss = checkpoint["best_loss"]

        logger.info(f"Checkpoint loaded from {filepath}")
        logger.info(f"Global step: {self.global_step}")
        logger.info(f"Best loss: {self.best_loss:.6f}")


def create_synthetic_training_data(
    num_samples: int = 1000, embedding_dim: int = 384
) -> tuple[np.ndarray, np.ndarray]:
    """Create random vectors of length 1 for a test of the training loop.

    Args:
        num_samples: Number of training samples. The evaluation set has a fifth of them.
        embedding_dim: Embedding dimension

    Returns:
        (train_embeddings, eval_embeddings)
    """
    logger.info(f"Creating {num_samples} random training samples")

    train_embeddings = np.random.randn(num_samples, embedding_dim)
    train_embeddings = train_embeddings / np.linalg.norm(train_embeddings, axis=1, keepdims=True)

    eval_embeddings = np.random.randn(num_samples // 5, embedding_dim)
    eval_embeddings = eval_embeddings / np.linalg.norm(eval_embeddings, axis=1, keepdims=True)

    return train_embeddings, eval_embeddings
