# scripts/export_torchscript.py
import torch, numpy as np, os
from train_audio_clf_from_cache import MLP  # ensure scripts folder is python path

ckpt = "outputs/clf_ep6.pt"
# infer dim from one embedding
import glob
f = glob.glob("data/embeddings/*.npz")[0]
emb = np.load(f)["emb"]
in_dim = emb.shape[0]

model = MLP(in_dim)
model.load_state_dict(torch.load(ckpt, map_location="cpu"))
model.eval()

# example input
example = torch.randn(1, in_dim)
traced = torch.jit.trace(model, example)
out_path = "outputs/clf_ep6_torchscript.pt"
traced.save(out_path)
print("Saved TorchScript model to", out_path)
