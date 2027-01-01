"""Save only the tensors a training run changed, as fp16, so the checkpoint is small enough for git.
The rest comes from EasyOCR's public `arabic_g1` weights when loading (common.load_finetuned).

    python export.py stage_a.pt weights/stage_a.pt
"""
import os, sys
import torch
from common import load_reader, raw_model

src, dst = sys.argv[1], sys.argv[2]
# Both on the CPU: on a GPU machine the reader's weights load onto the GPU.
ckpt = torch.load(src, map_location='cpu')
base = {k: v.cpu() for k, v in raw_model(load_reader()).float().state_dict().items()}

delta = {}
for k, v in ckpt['state'].items():
    if k not in base or base[k].shape != v.shape or not torch.equal(base[k], v):
        delta[k] = v.half() if v.is_floating_point() else v

os.makedirs(os.path.dirname(dst) or '.', exist_ok=True)
torch.save({'delta': delta, 'chars': ckpt['chars'], 'history': ckpt['history']}, dst)
groups = sorted({k.rsplit('.', 2)[0] for k in delta})
print(f'{dst}: {len(delta)} tensors, {os.path.getsize(dst) / 1e6:.1f} MB; changed: {", ".join(groups)}')
