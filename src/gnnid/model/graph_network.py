"""A small graph neural network. It classifies a flow by its own features and by what its two hosts do."""

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GINEConv

from gnnid.acquisition.tables import FEATURES
from gnnid.common.seeds import generator
from gnnid.graph.window_graphs import WindowGraph
from gnnid.model.detector import Examples, Predictions, from_probabilities

WIDTH = 32
LAYERS = 2
EPOCHS = 30
WINDOWS_PER_STEP = 8
LEARNING_RATE = 5e-3
NO_TARGET = -100  # PyTorch leaves flows with this target out of the loss


class GraphNetwork:
    """With `messages=False` hosts learn nothing from their flows (the ablation "without edges").

    All hosts start equal. Whatever the network knows about a host, it learned from messages. Neither
    version gets host statistics yet, so they are not the variants c and d of the protocol.
    """

    def __init__(self, *, messages: bool = True) -> None:
        self.name = "graph network" if messages else "graph network without messages"
        self._messages = messages

    def fit(self, training: Examples, validation: Examples, seed: int) -> None:
        del validation  # nothing is tuned yet
        scored = training.is_scored
        targets = np.full(len(scored), NO_TARGET)
        self._classes, targets[scored] = np.unique(training.classes[scored], return_inverse=True)
        ends = np.cumsum([len(graph.flow_ids) for graph in training.graphs])
        targets = np.split(targets, ends[:-1])
        with_target = [i for i, target in enumerate(targets) if (target != NO_TARGET).any()]
        rng = generator(seed, "graph network")
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(int(rng.integers(2**31)))
            self._net = _Net(len(self._classes), messages=self._messages)
        optimizer = torch.optim.Adam(self._net.parameters(), lr=LEARNING_RATE)
        for _ in range(EPOCHS):
            order = rng.permutation(with_target)
            for first in range(0, len(order), WINDOWS_PER_STEP):
                chosen = order[first : first + WINDOWS_PER_STEP].tolist()
                scores = self._net(*_join([training.graphs[i] for i in chosen]))
                target = torch.from_numpy(np.concatenate([targets[i] for i in chosen]))
                loss = nn.functional.cross_entropy(scores, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

    @torch.no_grad()
    def predict(self, graphs: Sequence[WindowGraph]) -> Predictions:
        # One window at a time, so that no window can influence the result of another.
        scores = [self._net(*_join([graph])).softmax(dim=1) for graph in graphs]
        return from_probabilities(self._classes, torch.cat(scores).numpy())


class _Net(nn.Module):
    def __init__(self, classes: int, *, messages: bool) -> None:
        super().__init__()
        self._start = nn.Parameter(torch.randn(WIDTH))
        # A host adds up its flows, because an average would hide how many there are.
        layers = LAYERS if messages else 0
        self._from_source = nn.ModuleList(_layer() for _ in range(layers))
        self._from_destination = nn.ModuleList(_layer() for _ in range(layers))
        self._classify = nn.Sequential(
            nn.Linear(2 * WIDTH + len(FEATURES), WIDTH), nn.ReLU(), nn.Linear(WIDTH, classes)
        )

    def forward(self, n_hosts: int, edges: torch.Tensor, flows: torch.Tensor) -> torch.Tensor:
        hosts = self._start.expand(n_hosts, -1)
        for forward, backward in zip(self._from_source, self._from_destination, strict=True):
            total = forward(hosts, edges, flows) + backward(hosts, edges.flip(0), flows)
            # Without the logarithm, a flood larger than those in training gives absurd scores.
            hosts = total.relu().log1p()
        # Not hosts[edges[0]]: training would add up its gradients in a different order each time.
        source, destination = (hosts.index_select(0, end) for end in edges)
        return self._classify(torch.cat([source, destination, flows], dim=1))


def _layer() -> GINEConv:
    network = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.ReLU(), nn.Linear(WIDTH, WIDTH))
    return GINEConv(network, edge_dim=len(FEATURES))


def _join(graphs: Sequence[WindowGraph]) -> tuple[int, torch.Tensor, torch.Tensor]:
    """Several windows as one graph without connections between them: hosts, edges and features."""
    first_host = np.cumsum([0, *(len(graph.hosts) for graph in graphs)])
    edges = [graph.edges + first for graph, first in zip(graphs, first_host[:-1], strict=True)]
    features = np.concatenate([graph.features for graph in graphs]).astype(np.float32)
    joined = np.concatenate(edges, axis=1).astype(np.int64)
    return int(first_host[-1]), torch.from_numpy(joined), torch.from_numpy(features)
