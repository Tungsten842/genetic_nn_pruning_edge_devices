import copy
import operator

import torch
from torch import fx, nn
from torch.accelerator import current_accelerator
from torch.optim.swa_utils import update_bn
from ultralytics import YOLO
from ultralytics.models.yolo.segment import SegmentationTrainer
from ultralytics.nn.modules.block import Attention, C2f, PSABlock


class Tracer(fx.Tracer):
    traced_func_name = "_predict_once"

    # the channels of the attention are not pruned, so torch.fx doesn't look inside it
    def is_leaf_module(self, m, name):
        return isinstance(m, Attention) or super().is_leaf_module(m, name)

    # the model only checks options that we don't use
    def to_bool(self, x):
        return False


# gives a number to every channel and follows it through the model
def follow_channels(net):
    for m in net.modules():
        if isinstance(m, C2f):
            m.forward = m.forward_split  # torch.fx can't follow chunk()

    out = {}  # channels that come out of each operation
    layers = {}  # channels that each layer reads and writes
    tied = []  # channels that can only be removed together
    read = []  # channels that go into a convolution
    attention = []  # channels that go into an attention
    total = 3  # the image

    for node in Tracer().trace(net).nodes:
        if node.op == "placeholder":
            out[node] = torch.arange(3)
        elif node.op == "call_module":
            m = net.get_submodule(node.target)
            x = y = out[node.args[0]]
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)) and m.groups == 1:
                read.append(x)
                y = torch.arange(total, total + m.out_channels)
                total += m.out_channels
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.BatchNorm2d)):
                layers[node.target] = x, y
            if isinstance(m, Attention):
                attention.append(x)
            out[node] = y
        elif node.target is torch.cat:
            out[node] = torch.cat([out[n] for n in node.args[0]])
        elif node.target is operator.add:
            out[node] = out[node.args[0]]
            tied.append([out[n] for n in node.args])
        elif node.target == "split":  # the two halves must stay equal
            out[node] = out[node.args[0]].chunk(2)
            tied.append(out[node])
        elif node.target is operator.getitem:
            out[node] = out[node.args[0]][node.args[1]]
        elif node.op != "output":
            out[node] = out[node.args[0]]

    # tied channels become one group, with the number of the first one
    group = torch.arange(total, device=current_accelerator())
    for _ in tied:
        for a, b in tied:
            group[a] = group[b] = torch.minimum(group[a], group[b])
    layers = {name: (group[x], group[y]) for name, (x, y) in layers.items()}

    # the outputs of the model don't go into any convolution, so they stay whole
    prunable = torch.zeros(total, dtype=torch.bool, device=current_accelerator())
    prunable[group[torch.cat(read)]] = True
    prunable[group[torch.cat(attention)]] = False
    return layers, prunable


class Pruner:
    def __init__(self, weights="models/model.pt", batches=50, bn_batches=16):
        self.weights = weights
        self.base_model = YOLO(weights).to(current_accelerator())
        self.base_model.ckpt = None
        self.bn_batches = bn_batches
        self.images = []

        trainer = SegmentationTrainer(
            overrides={
                "model": weights,
                "data": "datasets/bdd100k_yolo",
                "batch": 8,
                "device": current_accelerator(),
                "workers": 1,
                "plots": False,
                "name": "taylor",
                "exist_ok": True,
            }
        )
        trainer._setup_train()
        net = trainer.model.train()
        self.layers, prunable = follow_channels(net)
        self.scores = torch.zeros(len(prunable), device=current_accelerator())

        # one gene for each group of channels, without the layers used only in training
        used = dict(YOLO(weights).model.fuse(verbose=False).named_modules())
        genes = {}
        for name, (_, y) in self.layers.items():
            if name in used and prunable[y].all():
                genes[int(y.min())] = y.unique()
        self.genes = list(genes.values())
        # an attention block adds its output to its input: without it the other layers
        # don't change, so it can be removed whole
        self.blocks = [n for n, m in net.named_modules() if isinstance(m, PSABlock)]

        for _, batch in zip(range(batches), trainer.train_loader):
            self.images.append(batch["img"])
            net.zero_grad()
            loss, _ = net(trainer.preprocess_batch(batch))
            loss.sum().backward()

            # first-order Taylor: how much the loss changes without each group
            change = torch.zeros_like(self.scores)
            for name, (_, y) in self.layers.items():
                m = net.get_submodule(name)
                if isinstance(m, (nn.BatchNorm2d, nn.ConvTranspose2d)):
                    c = m.weight * m.weight.grad
                    if isinstance(m, nn.ConvTranspose2d):  # it has no batchnorm
                        c = c.sum((0, 2, 3))
                    c = c + m.bias * m.bias.grad
                    change.index_add_(0, y, c.detach())
            self.scores += change**2

    # the chromosome of the original model: all the channels of each group, then 1 for
    # each attention block (0 removes it)
    def max_channels(self):
        return [len(gene) for gene in self.genes] + [1] * len(self.blocks)

    def prune(self, chromosome):
        keep = torch.ones_like(self.scores, dtype=torch.bool)
        channels = chromosome[: len(self.genes)]
        blocks = chromosome[len(self.genes) :]
        for gene, n in zip(self.genes, channels, strict=True):
            keep[gene] = False
            keep[gene[self.scores[gene].topk(n).indices]] = True

        model = copy.deepcopy(self.base_model)
        for name, (x, y) in self.layers.items():
            m = model.model.get_submodule(name)
            x, y = keep[x], keep[y]
            if isinstance(m, nn.BatchNorm2d):
                m.weight = nn.Parameter(m.weight[y])
                m.running_mean, m.running_var = m.running_mean[y], m.running_var[y]
                m.num_features = int(y.sum())
            else:
                if isinstance(m, nn.ConvTranspose2d):
                    m.weight = nn.Parameter(m.weight[x][:, y])
                elif m.groups == 1:
                    m.weight = nn.Parameter(m.weight[y][:, x])
                else:
                    m.weight = nn.Parameter(m.weight[y])
                    m.groups = int(y.sum())
                m.in_channels, m.out_channels = int(x.sum()), int(y.sum())
            if m.bias is not None:
                m.bias = nn.Parameter(m.bias[y])

        for name, kept in zip(self.blocks, blocks, strict=True):
            if not kept:
                model.model.set_submodule(name, nn.Identity())

        for m in model.model.modules():
            if isinstance(m, C2f):
                m.c = m.cv1.conv.out_channels // 2  # used by the export

        # the old averages of the batchnorms belong to the full model
        update_bn((x.to(current_accelerator()) / 255 for x in self.images[: self.bn_batches]), model.model)
        return model
