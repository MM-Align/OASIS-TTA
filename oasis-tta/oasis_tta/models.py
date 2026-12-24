"""Network definitions: the segmenter and the CMIR completion network."""
import torch
from monai.networks.nets import UNet


def build_segmenter():
    """3D U-Net, four MRI sequences in, three sigmoid region logits (ET, TC, WT) out."""
    return UNet(spatial_dims=3, in_channels=4, out_channels=3,
                channels=(32, 64, 128, 256, 512), strides=(2, 2, 2, 2),
                num_res_units=2, norm="BATCH", act="RELU", dropout=0.0)


def build_cmir():
    """Completion network G: [zero-filled volume, availability mask] (8 ch) -> 4 sequences."""
    return UNet(spatial_dims=3, in_channels=8, out_channels=4,
                channels=(16, 32, 64, 128), strides=(2, 2, 2),
                num_res_units=1, norm="BATCH", act="RELU", dropout=0.0)


def load_weights(model, checkpoint, device):
    model.to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    return model


def freeze(model):
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
