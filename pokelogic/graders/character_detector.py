"""The character detector: is a character standing on a tile next to the player? A small CNN on the 64 x 64 crop
around the player of a decoded frame predicts the four adjacency bits (up, down, left, right); it was trained on decoded
training playthroughs labelled by the game's object-collision state.
"""
import numpy as np
import torch
from torch import nn

Y0, Y1, X0, X1 = 48, 112, 96, 160


def network():
    return nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(4), nn.Flatten(),
                         nn.Linear(1024, 128), nn.ReLU(), nn.Linear(128, 4))


class CharacterDetector:
    def __init__(self, weights):
        self.net = network().cuda()
        self.net.load_state_dict(torch.load(weights, map_location='cuda'))
        self.net.eval()

    @torch.no_grad()
    def __call__(self, frames):
        """(N, 160, 240, 3) uint8 -> (N, 4) bool."""
        x = torch.tensor(np.asarray(frames)[:, Y0:Y1, X0:X1]).permute(0, 3, 1, 2).float().cuda() / 255
        return (torch.sigmoid(self.net(x)) > .5).cpu().numpy()
