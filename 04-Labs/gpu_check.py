import torch

if not torch.cuda.is_available():
    raise SystemExit("请在云端 CUDA PyTorch 环境运行")
print(torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda)
table = torch.tensor([7, 2], device="cuda")
p = torch.tensor([3, 4, 5], device="cuda")
slots = table[p // 4] * 4 + p % 4
assert slots.tolist() == [31, 8, 9]
slots = torch.cat([slots, slots.new_tensor([-1])])
cache = torch.full((32, 2), -99, device="cuda")
values = torch.arange(8, device="cuda").reshape(4, 2)
valid = slots >= 0
cache[slots[valid]] = values[valid]
expected = torch.full_like(cache, -99)
expected[31], expected[8], expected[9] = values[0], values[1], values[2]
assert torch.equal(cache, expected)
print("R04 PASS", slots.tolist())

torch.manual_seed(42)
for t in (0.5, 2.0):
    logits = torch.tensor([[0., 1.]], device="cuda").repeat(10000, 1)
    probs = (logits / t).softmax(-1)
    samples = torch.multinomial(probs, 1)
    print("R05 reference", t, probs[0, 1].item(), samples.float().mean().item())
