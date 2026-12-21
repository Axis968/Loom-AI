from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loom.config import LoomConfig
from loom.model import LoomForCausalLM
from loom.tokenizer import LoomTokenizer

SAMPLE_FR = (
    "Le petit chat dort sur le tapis rouge. Les enfants jouent dans le jardin avec le chien. "
    "L'été à Paris est très agréable. Où est passé le ballon ? Il est tombé dans la rivière. "
    "Marie lit un livre passionnant pendant que Paul prépare le dîner. "
    "La pluie tombe doucement sur les toits de la vieille ville. "
    "Le train pour Marseille partira demain matin à huit heures. "
    "Nous aimons beaucoup les promenades en forêt au mois d'octobre. "
    "Le boulanger vend du pain chaud et des croissants dorés. "
    "Les oiseaux chantent dans les arbres au lever du soleil. "
    "Un renard traverse le chemin sans faire le moindre bruit. "
    "Les élèves écoutent attentivement la maîtresse raconter une histoire. "
)


@pytest.fixture(scope="session")
def sample_text_file(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("corpus") / "sample_fr.txt"
    path.write_text((SAMPLE_FR + "\n") * 25, encoding="utf-8")
    return path


@pytest.fixture(scope="session")
def tokenizer(sample_text_file: Path) -> LoomTokenizer:
    return LoomTokenizer.train([sample_text_file], vocab_size=320, min_frequency=2)


def tiny_config(**overrides) -> LoomConfig:
    base = dict(
        vocab_size=64,
        d_model=32,
        n_layers=3,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        use_moe=True,
        moe_every=2,
        n_experts=4,
        top_k=2,
        expert_d_ff=48,
        max_seq_len=64,
        dropout=0.0,
        tie_embeddings=True,
    )
    base.update(overrides)
    return LoomConfig(**base)


@pytest.fixture()
def small_config() -> LoomConfig:
    return tiny_config()


@pytest.fixture()
def small_model(small_config: LoomConfig) -> LoomForCausalLM:
    torch.manual_seed(0)
    return LoomForCausalLM(small_config).eval()
