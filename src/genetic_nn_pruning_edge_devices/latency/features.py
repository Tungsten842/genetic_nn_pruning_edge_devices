from copy import deepcopy

import numpy as np
import torch
from torch import nn
from ultralytics.utils.torch_utils import get_flops, get_num_params

# height and width of the images in the Validator: with rect=True the 1280x720 photos
# are not padded to a square
IMAGE_SIZE = [384, 672]

layouts = {}  # one for each choice of the attention blocks, filled by features()


# what pruning the channels doesn't change: which convolutions run, in which order and
# on which image sizes. The model runs only here, on the CPU: a GPU can take seconds for
# each new shape
def find_layout(model):
    net = deepcopy(model.model).cpu().fuse(verbose=False)  # fuse changes the model
    flops, params = get_flops(net, IMAGE_SIZE) * 1e9, get_num_params(net)
    names = {m: name for name, m in net.named_modules()}  # like model.0.conv
    layers = []

    def hook(m, args, out):
        layers.append(
            dict(
                name=names[m],
                index=int(names[m].split(".")[1]),
                kernel=m.kernel_size,
                stride=IMAGE_SIZE[0] // out.shape[2],
                bias=m.bias is not None,
                area_in=args[0].shape[2:].numel(),
                area_out=out.shape[2:].numel(),
            )
        )

    for m in names:
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            m.register_forward_hook(hook)
    with torch.no_grad():
        net.eval()(torch.zeros(1, 3, *IMAGE_SIZE))

    layout = dict(
        layers=layers, backbone=len(net.yaml["backbone"]), head=len(net.model) - 1
    )
    # the products inside the attention are only in gflops: pruning doesn't change them
    table = layer_table(model.model, layout)
    layout["other_flops"] = round(flops - sum(layer["flops"] for layer in table))
    layout["other_params"] = params - sum(layer["params"] for layer in table)
    return layout


# one dict for each convolution, from the channels that are left: the model doesn't run
def layer_table(net, layout):
    table = []
    for layer in layout["layers"]:
        m = net.get_submodule(layer["name"])
        weights = m.in_channels * m.out_channels // m.groups * m.kernel_size[0] ** 2
        # a transposed convolution does its work on the input map
        transposed = isinstance(m, nn.ConvTranspose2d)
        area = layer["area_in"] if transposed else layer["area_out"]
        activation = m.out_channels * layer["area_out"]
        table.append(
            dict(
                layer,
                flops=2 * weights * area,
                params=weights + m.out_channels * layer["bias"],
                activation=activation,
                memory=m.in_channels * layer["area_in"] + activation + weights,
                channels=m.in_channels * m.out_channels,
            )
        )
    return table


def features(model, chromosome, full):
    blocks = tuple(c for c, n in zip(chromosome, full) if n == 1)
    if blocks not in layouts:
        layouts[blocks] = find_layout(model)
    layout = layouts[blocks]
    layers = layer_table(model.model, layout)

    def total(key, keep=lambda layer: True):
        return sum(layer[key] for layer in layers if keep(layer))

    flops, memory = total("flops"), total("memory")
    backbone, head = layout["backbone"], layout["head"]
    ratios = np.array(chromosome) / full
    row = dict(
        gflops=(flops + layout["other_flops"]) / 1e9,
        params=total("params") + layout["other_params"],
        activation_volume=total("activation"),
        memory_access_cost=memory,  # in elements, as in ShuffleNet V2
        arithmetic_intensity=flops / (2 * memory),  # FLOPs for each byte, in FP16
        mean_keep_ratio=float(ratios.mean()),
        std_keep_ratio=float(ratios.std()),
    )
    for k in (1, 3):  # the transposed convolution is 2x2, so it is not counted here
        row[f"flops_{k}x{k}"] = total("flops", lambda x: x["kernel"] == (k, k))
        row[f"params_{k}x{k}"] = total("params", lambda x: x["kernel"] == (k, k))
    for s in (8, 16, 32):
        row[f"flops_stride_{s}"] = total("flops", lambda x: x["stride"] == s)
    proto = f"model.{head}.proto."
    row.update(
        activation_volume_stride_8=total("activation", lambda x: x["stride"] == 8),
        proto_head_flops=total("flops", lambda x: x["name"].startswith(proto)),
        backbone_flops_ratio=total("flops", lambda x: x["index"] < backbone) / flops,
        neck_flops_ratio=total("flops", lambda x: backbone <= x["index"] < head)
        / flops,
        adjacent_channels=[layer["channels"] for layer in layers],
    )
    return row
