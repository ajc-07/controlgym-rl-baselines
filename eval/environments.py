"""Set of ControlGym evaluation environments."""

ENVIRONMENTS = {
    "he1": {"id": "he1", "kwargs": {"n_steps": 100}},
    "cdr_stable": {
        "id": "convection_diffusion_reaction",
        "kwargs": {
            "n_steps": 100,
            "n_state": 64,
            "n_observation": 10,
            "n_action": 8,
            "reaction_constant": -0.1,
        },
    },
    "cdr_unstable": {
        "id": "convection_diffusion_reaction",
        "kwargs": {
            "n_steps": 100,
            "n_state": 64,
            "n_observation": 10,
            "n_action": 8,
            "reaction_constant": 0.1,
        },
    },
    "burgers": {"id": "burgers", "kwargs": {"n_steps": 100, "n_state": 64}},
}
