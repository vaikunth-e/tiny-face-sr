"""Checkpoint publication and reproducible batch order shared by trainers"""

from pathlib import Path


def atomic_save(path, state):
    """Publish a checkpoint only after serialization has completed"""
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


class BatchOrder:
    """Save shuffle state and cursor so resumed batches match uninterrupted training"""

    def __init__(self, length, seed):
        import torch

        self.length = length
        self.generator = torch.Generator().manual_seed(seed)
        self.order = torch.randperm(length, generator=self.generator)
        self.cursor = 0

    def next(self, size):
        """Return the next complete batch, reshuffling when the remaining suffix is too short"""
        import torch

        if size > self.length or size < 1:
            raise ValueError("Batch size exceeds dataset")
        if self.cursor + size > self.length:
            self.order = torch.randperm(self.length, generator=self.generator)
            self.cursor = 0
        values = self.order[self.cursor : self.cursor + size].tolist()
        self.cursor += size
        return values

    def state_dict(self):
        """Save both the current permutation and the generator state for future reshuffles"""
        return {
            "length": self.length,
            "order": self.order,
            "cursor": self.cursor,
            "generator_state": self.generator.get_state(),
        }

    def load_state_dict(self, state):
        """Restore the sample cursor and reject a changed dataset length"""
        if state["length"] != self.length:
            raise ValueError("Dataset length changed")
        self.order = state["order"]
        self.cursor = state["cursor"]
        self.generator.set_state(state["generator_state"])
