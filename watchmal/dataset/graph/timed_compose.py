"""
TimedCompose: torch_geometric.transforms.Compose with the time of each transform recorded per event (2026-12-10), for the
engine's data-loading timing (watchmal/engine/graph/reconstruction.py, sub_train).

Each event gets transform_s, a (1, 1 + number of transforms) float tensor in seconds: the dataset's read of the event (the
read_s its __getitem__ sets before the transforms, NaN if it sets none), then one entry per transform in order. PyG batching
stacks it to (events, 1 + number of transforms). It is attached to the Data the chain ends with: the 'data' entry when the
last transform (ConvertAndToDict) returns a dict. names gives the column names.
"""
import time

import torch
import torch_geometric.transforms as T


class TimedCompose(T.Compose):
    @property
    def names(self):
        return ['read'] + [type(t).__name__ for t in self.transforms]

    def forward(self, data):
        if 'read_s' in data:
            times = [float(data.read_s)]
            del data.read_s
        else:
            times = [float('nan')]
        for transform in self.transforms:
            t0 = time.perf_counter()
            data = transform(data)
            times.append(time.perf_counter() - t0)
        target = data['data'] if isinstance(data, dict) else data
        target.transform_s = torch.tensor([times], dtype=torch.float32)
        return data
