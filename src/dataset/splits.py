"""Scene split constants for Replica dataset (matches milestone requirements)."""

# All available Replica scenes
REPLICA_SCENES = [
    "office0", "office1", "office2", "office3", "office4",
    "room0", "room1", "room2",
]

# Training: 6 scenes
TRAIN_SCENES = ["office0", "office1", "office2", "office3", "room0", "room1"]

# Evaluation: 2 scenes
EVAL_SCENES = ["office4", "room2"]

# Set variants for membership checks
TRAIN_SCENES_SET = frozenset(TRAIN_SCENES)
EVAL_SCENES_SET = frozenset(EVAL_SCENES)
