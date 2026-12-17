import os
import torch
import torch.distributed as dist

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
try:
    rank, n = dist.get_rank(), dist.get_world_size()
    assert n == 2
    x = torch.tensor([rank+1.], device="cuda")
    dist.all_reduce(x)
    assert x.item() == 3.
    for size in (4096, 1048576, 33554432):
        x = torch.zeros(size//4, device="cuda", dtype=torch.float32)
        for _ in range(10):
            dist.all_reduce(x)
        dist.barrier()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(100):
            dist.all_reduce(x)
        end.record()
        end.synchronize()
        ms = torch.tensor([start.elapsed_time(end)/100], device="cuda")
        dist.all_reduce(ms, op=dist.ReduceOp.MAX)
        if rank == 0:
            print(size, "bytes", ms.item(), "ms", size/ms.item()/1e6, "GB/s")
finally:
    dist.destroy_process_group()
