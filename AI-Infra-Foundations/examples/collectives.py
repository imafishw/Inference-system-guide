import os
import torch
import torch.distributed as dist
from datetime import timedelta

local = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local)
dist.init_process_group("nccl", timeout=timedelta(seconds=120))
try:
    rank = dist.get_rank()
    assert dist.get_world_size() == 2
    x = torch.tensor([1, 2], device="cuda") + 2 * rank
    parts = [torch.empty_like(x) for _ in range(2)]
    dist.all_gather(parts, x)
    assert torch.cat(parts).tolist() == [1, 2, 3, 4]
    total = x.clone()
    dist.all_reduce(total, op=dist.ReduceOp.SUM)
    assert total.tolist() == [4, 6]
    shard = torch.empty_like(x[:1])
    dist.reduce_scatter_tensor(shard, x)
    merged = torch.empty_like(x)
    dist.all_gather_into_tensor(merged, shard)
    torch.testing.assert_close(merged, total)
    root = x.clone()
    dist.broadcast(root, src=0)
    assert root.tolist() == [1, 2]
    print(rank, local, torch.cuda.get_device_name(local), shard.item(), x.tolist(), total.tolist(), root.tolist(), "PASS")
finally:
    dist.destroy_process_group()
