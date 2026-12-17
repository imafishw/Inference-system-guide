import io
import sys
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)
torch.set_num_threads(1)
device = torch.device(sys.argv[1] if len(sys.argv) > 1 else 'cpu')
x = torch.arange(24).reshape(2, 3, 4)
assert x.transpose(0, 1).stride() == (4, 12, 1)
assert (x + torch.arange(4)).shape == (2, 3, 4)
v = x[:, 1]
v[0, 0] = -1
assert x[0, 1, 0].item() == -1

w = torch.tensor(2., requires_grad=True)
for _ in range(2):
    ((3*w-1)**2).backward()
assert w.grad.item() == 60
print("PASS tensor + accumulated gradient", w.grad.item())

# Predict the next symbol of a repeating 8-symbol sequence.
ids = (torch.arange(8)[:, None] + torch.arange(7)) % 8
loader = DataLoader(TensorDataset(ids[:, :-1], ids[:, 1:]), batch_size=8)

class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(8, 16)
        self.attn = nn.MultiheadAttention(16, 2, dropout=0.1, batch_first=True)
        self.head = nn.Linear(16, 8)

    def forward(self, tokens):
        h = self.embed(tokens)
        t = tokens.size(1)
        mask = torch.ones(t, t, device=tokens.device, dtype=torch.bool).triu(1)
        z, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        return self.head(h + z)

model = TinyLM().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=0.02)
model.train()
for step in range(60):
    for batch, target in loader:
        batch, target = batch.to(device), target.to(device)
        opt.zero_grad(set_to_none=True)
        logits = model(batch)
        loss = nn.functional.cross_entropy(logits.reshape(-1, 8), target.reshape(-1))
        loss.backward()
        opt.step()
        if step in (0, 59):
            print("step", step, "loss", loss.item())

model.eval()
buffer = io.BytesIO()
torch.save(model.state_dict(), buffer)
buffer.seek(0)
restored = TinyLM().to(device)
restored.load_state_dict(torch.load(buffer, map_location=device, weights_only=True))
restored.eval()
with torch.inference_mode():
    expected = model(batch)
    torch.testing.assert_close(restored(batch), expected)
    altered = batch.clone()
    altered[:, -1] = (altered[:, -1] + 1) % 8
    torch.testing.assert_close(model(altered)[:, :-1], expected[:, :-1])
    assert torch.equal(expected.argmax(-1), target)
    seq = torch.tensor([[0, 1]], device=device)
    for _ in range(4):
        token = restored(seq)[:, -1].argmax(-1, keepdim=True)
        seq = torch.cat([seq, token], dim=1)
    print("PASS", device, "generated", seq.tolist())
