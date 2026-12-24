from torch import nn
from torch.optim.swa_utils import update_bn
from ultralytics import YOLO
from ultralytics.models.yolo.segment import SegmentationTrainer
from ultralytics.nn.modules.block import Bottleneck

from genetic_nn_pruning_edge_devices.model.evaluate import evaluate


# convolutions whose output goes into only one other convolution
def prunable(net):
    m = net.model
    pairs = [
        (m[0], m[1]),
        (m[1], m[2].cv1),
        (m[3], m[4].cv1),
        (m[5], m[6].cv1),
        (m[7], m[8].cv1),
    ]
    pairs += [(b.cv1, b.cv2) for b in net.modules() if isinstance(b, Bottleneck)]
    return pairs


class Pruner:
    def __init__(self, weights, batches=50):
        self.weights = weights
        self.images = []

        trainer = SegmentationTrainer(
            overrides=dict(
                model=weights,
                data="datasets/bdd100k_yolo",
                batch=8,
                device="cuda",
                workers=1,
                mosaic=0,
                amp=False,
                plots=False,
                name="taylor",
                exist_ok=True,
            )
        )
        trainer._setup_train()
        net = trainer.model.train()

        bns = [conv.bn for conv, _ in prunable(net)]
        self.scores = [0] * len(bns)

        for _, batch in zip(range(batches), trainer.train_loader):
            self.images.append(batch["img"])
            net.zero_grad()
            loss, _ = net(trainer.preprocess_batch(batch))
            loss.sum().backward()

            # first-order Taylor: how much the loss changes without each channel
            for i, bn in enumerate(bns):
                change = bn.weight * bn.weight.grad + bn.bias * bn.bias.grad
                self.scores[i] += change.detach() ** 2

    def prune(self, chromosome):
        model = YOLO(self.weights).to("cuda")
        pairs = prunable(model.model)

        for (a, b), score, n in zip(pairs, self.scores, chromosome, strict=True):
            keep = score.topk(n).indices.sort().values
            conv, bn, next_conv = a.conv, a.bn, b.conv

            conv.weight = nn.Parameter(conv.weight[keep])
            bn.weight = nn.Parameter(bn.weight[keep])
            bn.bias = nn.Parameter(bn.bias[keep])
            bn.running_mean = bn.running_mean[keep]
            bn.running_var = bn.running_var[keep]
            next_conv.weight = nn.Parameter(next_conv.weight[:, keep])

            conv.out_channels = bn.num_features = next_conv.in_channels = n

        # the old averages of the batchnorms belong to the full model
        update_bn((x.cuda() / 255 for x in self.images), model.model)
        return model


def main():
    pruner = Pruner("models/model.pt")
    pruned = pruner.prune(
        [16, 24, 48, 96, 192, 8, 16, 24, 24, 48, 48, 24, 24, 16, 16, 24, 24, 48]
    )

    for model in (YOLO("models/model.pt"), pruned):
        print("mask mAP50-95:", evaluate(model).seg.map)


if __name__ == "__main__":
    main()
