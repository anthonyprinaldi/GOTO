import torch.nn as nn
import matplotlib.pyplot as plt
import torch


class ExampleNetwork(nn.Module):

    def __init__(self, hidden_dim: int):
        super().__init__()
    
        self.model = nn.Sequential(
            nn.Linear(4, hidden_dim, bias=False),
            nn.Linear(hidden_dim, 4, bias=False),
        )
    
    def forward(self, batch: torch.Tensor):
        return self.model(batch)
