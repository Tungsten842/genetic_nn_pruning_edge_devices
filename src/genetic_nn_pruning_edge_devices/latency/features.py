from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.accelerator import current_accelerator
from ultralytics.utils.torch_utils import get_flops, get_num_params

# height and width of the images in the Validator: with rect=True the 1280x720 photos
# are not padded to a square
IMAGE_SIZE = [384, 672]


# one dict for each convolution, in the order in which they run
def layer_table(net):
    names = {m: name for name, m in net.named_modules()}  # like model.0.conv
    layers = []

    def hook(m, args, out):
        x, w = args[0], m.weight
        # a transposed convolution does its work on the input map
        area = x if isinstance(m, nn.ConvTranspose2d) else out
        layers.append(
            dict(
                name=names[m],
                index=int(names[m].split(".")[1]),
                kernel=m.kernel_size,
                stride=IMAGE_SIZE[0] // out.shape[2],
                flops=2 * w.numel() * area.shape[2] * area.shape[3],
                params=w.numel() + (0 if m.bias is None else m.bias.numel()),
                activation=out.numel(),
                memory=x.numel() + out.numel() + w.numel(),
                channels=m.in_channels * m.out_channels,
            )
        )

    for m in names:
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            m.register_forward_hook(hook)
    with torch.no_grad():
        net.eval()(torch.zeros(1, 3, *IMAGE_SIZE, device=current_accelerator()))
    return layers


def features(model, chromosome, full):
    net = deepcopy(model.model).fuse(verbose=False)  # fuse changes the model
    gflops, params = get_flops(net, IMAGE_SIZE), get_num_params(net)
    # the products inside the attention are only in gflops: pruning doesn't change them
    layers = layer_table(net)

    def total(key, keep=lambda layer: True):
        return sum(layer[key] for layer in layers if keep(layer))

    flops, memory = total("flops"), total("memory")
    backbone, head = len(net.yaml["backbone"]), len(net.model) - 1
    ratios = np.array(chromosome) / full
    row = dict(
        gflops=gflops,
        params=params,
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
