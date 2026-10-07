"""Random horizontal and vertical flips for sam3.train datapoints (sam3_finetune.train.flips).
Top-down images have no up or left, so a flipped image is as real as the original.
sam3 ships hflip only; vflip mirrors it. Runs on the PIL image, before resizing."""

from __future__ import annotations

import random

import torch
import torchvision.transforms.functional as F
from sam3.train.transforms.basic_for_api import hflip


def vflip(datapoint, index):
    datapoint.images[index].data = F.vflip(datapoint.images[index].data)
    w, h = datapoint.images[index].data.size
    for obj in datapoint.images[index].objects:
        obj.bbox = obj.bbox.view(1, 4)[:, [0, 3, 2, 1]] * torch.as_tensor([1, -1, 1, -1]) + torch.as_tensor([0, h, 0, h])
        if obj.segment is not None:
            obj.segment = F.vflip(obj.segment)
    for query in datapoint.find_queries:
        if query.semantic_target is not None:
            query.semantic_target = F.vflip(query.semantic_target)
        if query.image_id == index and query.input_bbox is not None:
            query.input_bbox = query.input_bbox[:, [0, 3, 2, 1]] * torch.as_tensor([1, -1, 1, -1]) + torch.as_tensor([0, h, 0, h])
        if query.image_id == index and query.input_points is not None:
            raise NotImplementedError("vflip of point prompts")
    return datapoint


class RandomFlipsAPI:
    """Each image flipped left-right with probability p, then top-bottom with probability p."""

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, datapoint, **kwargs):
        for i in range(len(datapoint.images)):
            if random.random() < self.p:
                datapoint = hflip(datapoint, i)
            if random.random() < self.p:
                datapoint = vflip(datapoint, i)
        return datapoint
