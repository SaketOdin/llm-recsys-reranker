"""Two-tower retrieval model (PyTorch, CPU).

* User tower: user-id embedding + MLP over the user's genre profile.
* Item tower: item-id embedding + MLP over genre multi-hot and release-decade one-hot.
* Loss: in-batch sampled softmax with logQ correction (subtract log of the item's sampling
  probability) so popular items are not over-penalised as negatives.
* ID dropout: during training an item id is replaced by a shared OOV id with probability
  ``id_dropout``, which forces the content path to carry signal. At inference, items with no
  interactions in the window use the OOV id, so **cold items still get a useful embedding**.
  Cold users use the OOV user id plus a genre profile (e.g. parsed from intent text).

Embeddings are L2-normalised, so inner product == cosine and an inner-product ANN index applies.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import structlog
import torch
from torch import nn
from torch.nn import functional as F

from rsr.candidates.ann import ExactIndex, FaissHNSWIndex, search_excluding
from rsr.features.store import Catalog, FeatureStore

log = structlog.get_logger(__name__)

TEMPERATURE = 0.1
DECADES = list(range(1900, 2030, 10))


def item_content(catalog: Catalog) -> np.ndarray:
    years = catalog.years
    onehot = np.zeros((len(catalog), len(DECADES) + 1), dtype=np.float32)
    for i, y in enumerate(years):
        if y <= 0:
            onehot[i, -1] = 1.0
        else:
            onehot[i, min(max((int(y) - 1900) // 10, 0), len(DECADES) - 1)] = 1.0
    return np.concatenate([catalog.genres, onehot], axis=1)


class TwoTowerNet(nn.Module):
    def __init__(self, n_users: int, n_items: int, n_genres: int, n_content: int, dim: int) -> None:
        super().__init__()
        self.n_users, self.n_items = n_users, n_items
        self.user_id = nn.Embedding(n_users + 1, dim)  # index n_users is the OOV user
        self.user_mlp = nn.Sequential(nn.Linear(n_genres, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.item_id = nn.Embedding(n_items + 1, dim)  # index n_items is the OOV item
        self.item_mlp = nn.Sequential(nn.Linear(n_content, dim), nn.ReLU(), nn.Linear(dim, dim))
        nn.init.normal_(self.user_id.weight, std=0.01)
        nn.init.normal_(self.item_id.weight, std=0.01)

    def user(self, uid: torch.Tensor, profile: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.user_id(uid) + self.user_mlp(profile), dim=-1)

    def item(self, iid: torch.Tensor, content: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.item_id(iid) + self.item_mlp(content), dim=-1)


class TwoTowerModel:
    def __init__(self, net: TwoTowerNet, user_emb: np.ndarray, item_emb: np.ndarray) -> None:
        self.net = net
        self.user_emb = user_emb
        self.item_emb = item_emb

    @classmethod
    def fit(cls, window: pd.DataFrame, catalog: Catalog, store: FeatureStore, positive_rating: float, dim: int,
            epochs: int, batch_size: int, lr: float, id_dropout: float, seed: int) -> TwoTowerModel:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        pos = window[(window["rating"] >= positive_rating) & window["user_id"].isin(store.users.ids)]
        if len(pos) < batch_size:
            pos = window[window["user_id"].isin(store.users.ids)]
        u = torch.as_tensor(store.users.map(pos["user_id"]))
        i = torch.as_tensor(catalog.vocab.map(pos["item_id"]))
        content = torch.as_tensor(item_content(catalog))
        profile = torch.as_tensor(store.user_genre_profile)
        freq = np.bincount(i.numpy(), minlength=len(catalog)).astype(np.float64)
        log_q = torch.as_tensor(np.log((freq + 1.0) / (freq.sum() + len(catalog))), dtype=torch.float32)

        net = TwoTowerNet(store.n_users, len(catalog), catalog.genres.shape[1], content.shape[1], dim)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        n = len(u)
        for epoch in range(epochs):
            perm = torch.as_tensor(rng.permutation(n))
            total = 0.0
            for start in range(0, n, batch_size):
                b = perm[start:start + batch_size]
                ub, ib = u[b], i[b]
                ib_in = torch.where(torch.rand(len(ib)) < id_dropout, torch.full_like(ib, len(catalog)), ib)
                ue = net.user(ub, profile[ub])
                ie = net.item(ib_in, content[ib])
                logits = ue @ ie.T / TEMPERATURE - log_q[ib][None, :]
                # identical items elsewhere in the batch are not negatives
                same = (ib[None, :] == ib[:, None]) & ~torch.eye(len(ib), dtype=torch.bool)
                logits = logits.masked_fill(same, -1e9)
                loss = F.cross_entropy(logits, torch.arange(len(ib)))
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss) * len(ib)
            log.debug("two_tower.epoch", epoch=epoch, loss=round(total / n, 4))
        model = cls(net, np.empty(0), np.empty(0))
        model.refresh_embeddings(catalog, store)
        return model

    @torch.no_grad()
    def refresh_embeddings(self, catalog: Catalog, store: FeatureStore) -> None:
        net = self.net.eval()
        n_items = len(catalog)
        iid = torch.arange(n_items)
        iid = torch.where(torch.as_tensor(store.item_count == 0), torch.full_like(iid, n_items), iid)
        self.item_emb = net.item(iid, torch.as_tensor(item_content(catalog))).numpy()
        uid = torch.arange(store.n_users)
        self.user_emb = net.user(uid, torch.as_tensor(store.user_genre_profile)).numpy()

    @torch.no_grad()
    def cold_user_embedding(self, genre_profile: np.ndarray) -> np.ndarray:
        prof = genre_profile.astype(np.float32)
        norm = np.linalg.norm(prof)
        prof = prof / norm if norm > 0 else prof
        uid = torch.tensor([self.net.n_users])
        return self.net.eval().user(uid, torch.as_tensor(prof)[None, :]).numpy()[0]

    def save(self, folder: Path) -> None:
        torch.save(self.net.state_dict(), folder / "two_tower.pt")
        dims = {"n_users": self.net.n_users, "n_items": self.net.n_items,
                "n_genres": self.net.user_mlp[0].in_features, "n_content": self.net.item_mlp[0].in_features,
                "dim": self.net.user_id.embedding_dim}
        (folder / "two_tower.json").write_text(json.dumps(dims))
        np.savez_compressed(folder / "two_tower_emb.npz", user_emb=self.user_emb, item_emb=self.item_emb)

    @classmethod
    def load(cls, folder: Path) -> TwoTowerModel:
        dims = json.loads((folder / "two_tower.json").read_text())
        net = TwoTowerNet(**dims)
        net.load_state_dict(torch.load(folder / "two_tower.pt", weights_only=True))
        z = np.load(folder / "two_tower_emb.npz")
        return cls(net, z["user_emb"], z["item_emb"])


class TwoTowerSource:
    name = "two_tower"

    def __init__(self, model: TwoTowerModel, index: ExactIndex | FaissHNSWIndex) -> None:
        self.model = model
        self.index = index

    def user_vector(self, user_idx: int | None, genre_hint: np.ndarray | None) -> np.ndarray | None:
        if user_idx is not None:
            return self.model.user_emb[user_idx]
        if genre_hint is not None and np.any(genre_hint > 0):
            return self.model.cold_user_embedding(genre_hint)
        return None

    def retrieve(self, user_idx: int | None, n: int, exclude: np.ndarray,
                 genre_hint: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        q = self.user_vector(user_idx, genre_hint)
        if q is None:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        return search_excluding(self.index, q, n, exclude)
