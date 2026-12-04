"""PyTorch + Hugging Face Transformer sentence embedding encoder."""

import json
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


class SentenceEmbeddingEncoder:
    """Encodes texts into L2-normalized sentence embeddings via mean pooling."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        max_length: int = 128,
        device: Optional[str] = None,
        local_files_only: bool = False,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.local_files_only = local_files_only
        self._tokenizer = None
        self._model = None

    def _load_model(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, local_files_only=self.local_files_only
        )
        self._model = AutoModel.from_pretrained(
            self.model_name, local_files_only=self.local_files_only
        )
        self._model.to(self.device)
        self._model.eval()

    @staticmethod
    def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Apply attention-masked mean pooling over token representations."""
        mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        summed = torch.sum(last_hidden_state * mask_expanded, dim=1)
        counts = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        return summed / counts

    @torch.inference_mode()
    def encode_texts(
        self,
        texts: Sequence[str],
        batch_size: int = 128,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Encode a sequence of texts into float32 L2-normalized embeddings."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        self._load_model()
        assert self._tokenizer is not None and self._model is not None

        all_embeddings: List[np.ndarray] = []
        iterator = range(0, len(texts), batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc=f"Encoding ({self.model_name})")

        for start in iterator:
            batch = list(texts[start : start + batch_size])
            encoded = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)

            outputs = self._model(**encoded)
            pooled = self.mean_pool(outputs.last_hidden_state, encoded["attention_mask"])
            normalized = F.normalize(pooled, p=2, dim=1)
            all_embeddings.append(normalized.cpu().numpy().astype(np.float32))

        return np.vstack(all_embeddings)

    @staticmethod
    def save_embeddings(
        embeddings: np.ndarray,
        news_ids: Sequence[str],
        output_dir: str | Path,
        prefix: str = "item_embeddings",
    ) -> Tuple[Path, Path]:
        """Persist embeddings matrix and aligned news ID index."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        emb_file = out_path / f"{prefix}.npy"
        ids_file = out_path / f"{prefix}_ids.json"

        np.save(emb_file, embeddings.astype(np.float32))
        with open(ids_file, "w", encoding="utf-8") as f:
            json.dump(list(news_ids), f)
        return emb_file, ids_file

    @staticmethod
    def load_embeddings(
        output_dir: str | Path,
        prefix: str = "item_embeddings",
    ) -> Tuple[np.ndarray, List[str]]:
        """Load cached embeddings matrix and aligned news ID list."""
        out_path = Path(output_dir)
        emb_file = out_path / f"{prefix}.npy"
        ids_file = out_path / f"{prefix}_ids.json"

        embeddings = np.load(emb_file).astype(np.float32)
        with open(ids_file, "r", encoding="utf-8") as f:
            news_ids = json.load(f)
        return embeddings, news_ids
