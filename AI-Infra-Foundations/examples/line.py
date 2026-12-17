import torch

torch.manual_seed(0)
x = torch.tensor([[0.], [1.], [2.], [3.]])
y = 2*x + 1
model = torch.nn.Linear(1, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
for step in range(201):
    optimizer.zero_grad(set_to_none=True)
    pred = model(x)
    assert pred.shape == y.shape
    loss = ((pred-y)**2).mean()
    loss.backward()
    if step in (0,1,10,200):
        print(step, "loss", loss.item(), "dw", model.weight.grad.item())
    optimizer.step()
with torch.no_grad():
    result = model(torch.tensor([[4.]]))
    print("w", model.weight.item(), "b", model.bias.item(), "prediction", result.item())
    torch.testing.assert_close(result, torch.tensor([[9.]]), atol=0.001, rtol=0)
