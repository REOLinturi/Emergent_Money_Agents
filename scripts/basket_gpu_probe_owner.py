"""Explicit saved Python-owner control for isolated computational probes."""
from __future__ import annotations

from pathlib import Path

from emergent_money.basket_gpu_population import ResidentBasketPopulation


def load_probe_owner(path):
    if path is None:
        return ResidentBasketPopulation
    path = Path(path).resolve()
    namespace = dict(__name__='emergent_money._basket_probe_owner',
        __package__='emergent_money', __file__=str(Path(__file__).resolve().parents[1] /
            'src/emergent_money/basket_gpu_population.py'))
    # Resolve relative imports/backend files in the real package, while using
    # only the explicitly selected saved Python control. Never production.
    exec(compile(path.read_text(encoding='utf-8'), str(path), 'exec'), namespace)
    return namespace['ResidentBasketPopulation']
