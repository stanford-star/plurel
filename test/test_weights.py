import numpy as np

from plurel.graph import ROWWISE, apply_transform
from plurel.prior import Choices, TablePrior
from plurel.weights import SAMPLERS, activation, weights


def test_every_sampler_gives_unit_norm_weights_per_output():
    rng = np.random.default_rng(0)
    for name in SAMPLERS:
        for d_in, d_out in ((1, 1), (1, 6), (9, 2), (64, 64)):
            w = weights(name, d_in, d_out, rng)
            assert w.shape == (d_in, d_out) and np.isfinite(w).all()
            np.testing.assert_allclose(np.linalg.norm(w, axis=0), 1.0)
    x = rng.normal(0.0, 4.0, (200, 5))
    assert all(np.isfinite(apply_transform(activation(rng), x)).all() for _ in range(500))
    assert not {activation(rng, width=1) for _ in range(500)} & set(ROWWISE)


def test_matrix_and_mlp_edges_drive_whole_tables():
    prior = TablePrior(edge_families=Choices(("matrix", "mlp")))
    for seed in range(20):
        frame = prior.realize(seed).sample(300, seed=seed)
        assert all(frame[c].nunique() > 1 for c in frame if frame[c].notna().sum() >= 50), seed
