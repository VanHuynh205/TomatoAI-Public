import math

import torch

from ai.fruit_regroup import cluster_by_embedding


def _unit(deg: float) -> list[float]:
    return [math.cos(math.radians(deg)), math.sin(math.radians(deg))]


def test_cluster_by_embedding_transitive_and_threshold() -> None:
    ab = math.degrees(math.acos(0.95))
    bc = math.degrees(math.acos(0.93))
    emb = torch.tensor([_unit(0), _unit(ab), _unit(ab + bc), _unit(180)])
    assert float(emb[0] @ emb[2]) < 0.92  # a-c alone is below threshold
    assert cluster_by_embedding(["a", "b", "c", "d"], emb, 0.92) == {
        "a": "a",
        "b": "a",
        "c": "a",
        "d": "d",
    }
