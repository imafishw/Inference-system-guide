import torch
from torch import nn

x = torch.arange(12., device="cuda").reshape(3, 4)
v = x[1:, ::2]
print(v, v.stride(), v.storage_offset())
assert v.storage_offset() + sum(v.stride()) == 10
snapshot = v.detach().clone()
v.detach()[0, 0] = -1
assert x[1, 0] == -1 and snapshot[0, 0] == 4

torch.manual_seed(7)
model = nn.Linear(2, 1, bias=False, device="cuda")
data = torch.tensor([[1., 2.], [3., 4.]], device="cuda")
target = torch.tensor([[1.], [0.]], device="cuda")
opt = torch.optim.SGD(model.parameters(), lr=0.01)
for step in range(2):
    opt.zero_grad(set_to_none=True)
    pred = model(data)
    assert pred.shape == target.shape
    loss = (pred - target).square().mean()
    loss.backward()
    expected = 2 * (pred.detach() - target).T @ data / target.numel()
    torch.testing.assert_close(model.weight.grad, expected)
    print(step, loss.item(), expected)
    opt.step()

restored = nn.Linear(2, 1, bias=False, device="cuda")
restored.load_state_dict(model.state_dict())
restored.eval()
with torch.inference_mode():
    torch.testing.assert_close(restored(data), model(data))
print("PASS")
