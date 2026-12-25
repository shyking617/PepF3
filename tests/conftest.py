"""Build small deterministic test weights locally, without downloading checkpoints."""
import jax
import numpy as np
import pytest

from pepf3 import Potential


@pytest.fixture(scope="session")
def water_model(tmp_path_factory):
    path = tmp_path_factory.mktemp("weights") / "water.model"
    inputs = dict(
        species=np.array([8, 1, 1], np.int32),
        coordinates=np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]], np.float32),
        natoms=np.array([3], np.int32),
        batch_index=np.zeros(3, np.int32),
    )
    model = Potential(
        cutoff=5.1,
        preprocessing=dict(
            graph_filter=dict(cutoff=3.5, graph_key="graph_angle", parent_graph="graph"),
            graph_angular_extension=dict(graph_key="graph_angle"),
            species_indexer=dict(output_key="species_index"),
        ),
        modules=dict(
            embedding=dict(module_name="ANI_AEV", species_order=["H", "O"],
                           graph_angle_key="graph_angle", embedding_key="aev"),
            energy=dict(module_name="SPECIES_INDEX_NET", hidden_neurons={"H": [8], "O": [8]},
                        activation="swish", input_key="aev", output_dim=1,
                        species_index_key="species_index", use_bias=True),
        ),
        energy_unit="ev", energy_terms=["energy"],
        example_data=inputs, rng_key=jax.random.PRNGKey(9),
    )
    model.save(path)
    return path
