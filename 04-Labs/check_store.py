import torch
from nanovllm.layers.attention import store_kvcache

torch.manual_seed(42)
# Splitting a wide projection leaves gaps between rows.
kv = torch.randn(4, 4, 128, device="cuda", dtype=torch.float16)
k, v = kv.chunk(2, dim=1)
slots = torch.tensor([255, 512, 513, -1], device="cuda", dtype=torch.int32)
kc = torch.full((3, 256, 2, 128), -99., device="cuda", dtype=k.dtype)
vc = kc.clone()
ref_k, ref_v = kc.clone(), vc.clone()
for i, (page, offset) in enumerate([(0, 255), (2, 0), (2, 1)]):
    ref_k[page, offset] = k[i]
    ref_v[page, offset] = v[i]
store_kvcache(k, v, kc, vc, slots)
torch.testing.assert_close(kc, ref_k, rtol=0, atol=0)
torch.testing.assert_close(vc, ref_v, rtol=0, atol=0)
print("PASS: K/V including untouched slots")
