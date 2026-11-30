"""Encoder members E1 (CLIP ViT-L/14) and E2 (DINOv2 ViT-L/14 + registers).
Architecture, input re-normalisation, LoRA and head are the same as source-encoders/train_enc.py (class EncoderMember).
Weights are loaded from one shipped file per member (base weights merged with the fine-tuned parameters); nothing is downloaded.
Input contract: the shared loader yields 224x224 RGB, bilinear resize, ImageNet-normalised tensors;
each member converts them internally to its own mean/std, exactly as in training and evaluation."""
import json
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMNET_MEAN, IMNET_STD = (.485, .456, .406), (.229, .224, .225)
LORA_R, LORA_ALPHA = 16, 32
MEMBERS = {
    'E1': dict(timm_id='vit_large_patch14_clip_224.openai', kw={}, tuning='ln', feat_l2=True,
               file='E1_clip_vit_l14.pt', mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711)),
    'E2': dict(timm_id='vit_large_patch14_reg4_dinov2.lvd142m', kw={'img_size': 224}, tuning='lora', feat_l2=False,
               file='E2_dinov2_vit_l14_reg4.pt', mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
}


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__(); self.base = base; self.scale = alpha / r
        self.lora_a = nn.Parameter(torch.empty(r, base.in_features)); self.lora_b = nn.Parameter(torch.zeros(base.out_features, r))
    def forward(self, x): return self.base(x) + F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale


class EncoderMember(nn.Module):
    def __init__(self, member):
        super().__init__()
        import timm
        spec = MEMBERS[member]; self.member = member; self.feat_l2 = spec['feat_l2']
        self.body = timm.create_model(spec['timm_id'], pretrained=False, num_classes=0, **spec['kw'])  # architecture only; weights come from the shipped file
        cfg = self.body.pretrained_cfg
        if tuple(cfg['mean']) != spec['mean'] or tuple(cfg['std']) != spec['std']:
            raise ValueError(f'{member}: timm mean/std differ from the values the member was trained with')
        mean, std = cfg['mean'], cfg['std']
        a = torch.tensor(IMNET_STD) / torch.tensor(std); b = (torch.tensor(IMNET_MEAN) - torch.tensor(mean)) / torch.tensor(std)
        self.register_buffer('re_a', a[:, None, None].clone()); self.register_buffer('re_b', b[:, None, None].clone())
        if spec['tuning'] == 'lora':
            for blk in self.body.blocks:
                blk.attn.qkv = LoRALinear(blk.attn.qkv, LORA_R, LORA_ALPHA)
                blk.attn.proj = LoRALinear(blk.attn.proj, LORA_R, LORA_ALPHA)
        self.head = nn.Linear(self.body.num_features, 1)
    def forward(self, x):
        f = self.body(x * self.re_a + self.re_b)
        if self.feat_l2: f = F.normalize(f.float(), dim=-1)
        return self.head(f).reshape(-1)


def load_encoder(path, member, device):
    """Strict, offline load of one shipped member file ({'metadata_json', 'state_dict'}); returns an FP32 eval-mode module."""
    bundle = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if set(bundle) != {'metadata_json', 'state_dict'}: raise ValueError(f'{member}: unexpected encoder file fields')
    meta = json.loads(bundle['metadata_json']); spec = MEMBERS[member]
    if meta.get('schema') != 'final-v4-encoder-1' or meta.get('member') != member or meta.get('timm_id') != spec['timm_id']:
        raise ValueError(f'{member}: encoder file is not the expected member')
    if meta.get('input_size') != 224 or meta.get('input_normalization') != 'imagenet' or meta.get('tuning') != spec['tuning']:
        raise ValueError(f'{member}: unsupported input contract')
    model = EncoderMember(member)
    model.load_state_dict(bundle['state_dict'], strict=True)
    return model.to(device).float().eval(), meta


class Fp16Autocast(nn.Module):
    """Runs one encoder under torch.autocast(float16) on CUDA and returns FP32 logits (release_policy.json encoder_precision = fp16). No-op on CPU."""
    def __init__(self, model):
        super().__init__(); self.model = model
    def forward(self, x):
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=x.device.type == 'cuda'):
            z = self.model(x)
        return z.float()
