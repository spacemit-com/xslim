"""Export a pretrained torchvision classifier with XSlim's optional TorchAO frontend."""

import argparse
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader
from torchao.quantization.pt2e import disable_observer, move_exported_model_to_eval
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e
from torchvision import models
from torchvision.ops import StochasticDepth

from xslim.torch import prepare
from xslim.torch.pt2e import XSlimQuantizer, export_onnx


WEIGHTS = {
    "resnet50": models.ResNet50_Weights.IMAGENET1K_V2,
    "mobilenet_v2": models.MobileNet_V2_Weights.IMAGENET1K_V2,
    "efficientnet_v2_s": models.EfficientNet_V2_S_Weights.IMAGENET1K_V1,
}


class Images:
    """Manifest rows contain a relative or absolute image path and an ImageNet class index."""

    def __init__(self, manifest, transform):
        self.samples = []
        self.transform = transform
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                path, label = line.rsplit(maxsplit=1)
                self.samples.append((manifest.parent / path, int(label)))
        if not self.samples:
            raise ValueError(f"Empty input manifest: {manifest}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=WEIGHTS)
    parser.add_argument("--weights", type=Path, required=True, help="Local torchvision state dict")
    parser.add_argument("--calibration", type=Path, required=True, help="Image manifest")
    parser.add_argument("--precision", choices=("w8a8", "w4a8", "w4a4"), default="w8a8")
    parser.add_argument("--train", type=Path, help="Train with fake quantization for one pass over this manifest")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--qat-strategy",
        choices=("ema", "frozen", "lsq"),
        help="Use legacy EMA (default), or initialize QAT from PTQ and freeze or learn scales",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.qat_strategy and not args.train:
        parser.error("--qat-strategy requires --train")
    if args.precision != "w8a8" and args.train and args.qat_strategy not in ("frozen", "lsq"):
        parser.error("For W4 training, select --qat-strategy frozen or lsq")
    if args.output.exists():
        parser.error("Choose a new output file")

    torch.manual_seed(123)
    transform = WEIGHTS[args.model].transforms()
    calibration = Images(args.calibration, transform)
    example = calibration[0][0].unsqueeze(0)
    model = models.get_model(args.model, weights=None)
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    qat = args.train is not None
    model.train(qat)
    # These training flags become constants during export.
    for module in model.modules():
        if isinstance(module, (StochasticDepth, nn.Dropout)):
            module.eval()

    ptq_init = args.qat_strategy in ("frozen", "lsq")
    quantizer = XSlimQuantizer(
        weight_bits=int(args.precision[1]),
        activation_bits=int(args.precision[3]),
        is_qat=qat,
        qparam_init="ptq" if ptq_init else None,
        qparam_update=args.qat_strategy,
    )
    prepared = prepare(model, (example,), quantizer=quantizer, freeze_bn=qat)
    with torch.no_grad():
        for inputs, _ in DataLoader(calibration, batch_size=args.batch_size):
            prepared(inputs)

    if qat:
        if ptq_init:
            quantizer.initialize_qat(prepared)
        else:
            prepared.apply(disable_observer)
        optimizer = torch.optim.SGD(prepared.parameters(), lr=1e-5, momentum=0.9)
        for inputs, labels in DataLoader(Images(args.train, transform), batch_size=args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(prepared(inputs), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(prepared.parameters(), 10.0, error_if_nonfinite=True)
            optimizer.step()
        move_exported_model_to_eval(prepared)

    converted = convert_pt2e(prepared)
    export_onnx(converted, (example,), args.output, input_names=["image"], output_names=["logits"])
    print(f"Exported {len(quantizer.decisions)} annotated layers to {args.output}")


if __name__ == "__main__":
    main()
