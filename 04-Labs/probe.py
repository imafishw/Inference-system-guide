"""Run in an installed nano-vLLM environment. One engine per process."""
import argparse
import math
from time import perf_counter
import torch
from nanovllm import LLM, SamplingParams


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--repeat", type=int, default=30)
    args = parser.parse_args()
    assert args.repeat > 0 and 1 <= args.tp <= torch.cuda.device_count()
    torch.manual_seed(42)
    llm = LLM(args.model, tensor_parallel_size=args.tp,
              max_num_seqs=32, max_model_len=1024,
              max_num_batched_tokens=2048, enforce_eager=not args.graph)
    sp = SamplingParams(temperature=0.8, max_tokens=16, ignore_eos=True)
    def run(batch):
        result = llm.generate(batch, sp, use_tqdm=False)
        assert [len(o["token_ids"]) for o in result] == [16] * len(batch)
    # Each first 256-token block uses a distinct ID except for the warm pair.
    run([[1] * 257])
    original = llm.scheduler.schedule
    def trace():
        seqs, prefill = original()
        if prefill:
            print("seq/cached/scheduled", [(s.seq_id, s.num_cached_tokens,
                                              s.num_scheduled_tokens) for s in seqs])
        return seqs, prefill
    llm.scheduler.schedule = trace
    try:
        run([[2] * 256 + [3], [2] * 256 + [4]])
        run([[5] * 256 + [3]])
        run([[5] * 256 + [4]])
        run([[6] * 256 + [4]])
    finally:
        llm.scheduler.schedule = original
    batch = [[10+i] * 64 for i in range(8)]
    for _ in range(3):
        run(batch)
    times = []
    for _ in range(args.repeat):
        torch.cuda.synchronize()
        start = perf_counter()
        run(batch)
        torch.cuda.synchronize()
        times.append(perf_counter()-start)
    times.sort()
    def pct(p):
        return times[math.ceil(p*len(times))-1] * 1000
    print("TP", args.tp, "graph", args.graph, "n", len(times))
    print("batch_ms_p50", pct(.5), "p95", pct(.95),
          "output_tok_s", len(batch)*16*len(times)/sum(times))
    print("batch_seconds", times)


if __name__ == "__main__":
    main()
