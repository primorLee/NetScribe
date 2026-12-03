"""Frozen pretrained visual encoder (DINOv2) for the expert networks of every environment family (the off-the-shelf pretrained encoder,
next to encoders trained on our own tasks). Patch Policy (arXiv 2607.18236) recommends DINOv2 / WebSSL as frozen
robot-learning backbones. Per camera: the CLS token and the patch tokens average-pooled over a grid x grid layout (so some spatial layout
survives the pooling), concatenated over cameras. The features are returned raw; the expert networks standardise them with statistics fixed on a
sample of training frames (`kmn.lowrank.make_input` with the checkpoint's `norm`), so the encoder itself never changes.
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DinoEncoder(nn.Module):
    def __init__(self, path, n_cams=2, grid=2, size=224, dtype=torch.float16):
        super().__init__()
        from transformers import AutoModel
        try:
            self.backbone = AutoModel.from_pretrained(path, dtype=dtype)
        except TypeError:  # older transformers
            self.backbone = AutoModel.from_pretrained(path, torch_dtype=dtype)
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        self.path, self.n_cams, self.grid, self.size = path, n_cams, grid, size
        self.hidden = self.backbone.config.hidden_size
        self.per_cam = (1 + grid * grid) * self.hidden
        self.out_dim = n_cams * self.per_cam
        self.register_buffer("img_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("img_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def spec(self):
        """What a checkpoint stores to rebuild this encoder."""
        return dict(type="dino", path=self.path, n_cams=self.n_cams, grid=self.grid, size=self.size)

    @torch.no_grad()
    def forward(self, im, augment=False):
        """im [B, cams, H, W, 3] uint8 (a tensor on the encoder's device) -> raw features [B, out_dim] float32."""
        B, C = im.shape[:2]
        x = im.reshape(B * C, *im.shape[2:]).permute(0, 3, 1, 2).float().div_(255.0)
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        x = ((x - self.img_mean) / self.img_std).to(self.backbone.dtype)
        with torch.autocast("cuda", enabled=False):  # the backbone runs in its own dtype whatever the caller's autocast is
            tokens = self.backbone(pixel_values=x).last_hidden_state  # [B*C, 1 + P, d]
        cls, patches = tokens[:, 0].float(), tokens[:, 1:].float()
        g = int(round(patches.shape[1] ** 0.5))
        assert g * g == patches.shape[1], "square patch grid expected"
        grid = F.adaptive_avg_pool2d(patches.reshape(B * C, g, g, -1).permute(0, 3, 1, 2), self.grid)  # [B*C, d, grid, grid]
        f = torch.cat([cls.unsqueeze(1), grid.flatten(2).transpose(1, 2)], dim=1).flatten(1)  # [B*C, (1 + grid^2) d]
        return f.reshape(B, C * f.shape[1])


def encoder_from_spec(spec, device):
    """Rebuild the encoder named by a checkpoint's `encoder` entry (see DinoEncoder.spec). The stored path is the one used at training
    time; set DINOV2_DIR (a local folder or a Hugging Face model id such as facebook/dinov2-base) to load the weights from elsewhere."""
    assert spec["type"] == "dino", spec
    return DinoEncoder(os.environ.get("DINOV2_DIR") or spec["path"], spec["n_cams"], spec["grid"], spec["size"]).to(device).eval()
