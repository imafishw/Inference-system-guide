import torch

def search(q, x, k, tile):
    assert 1 <= k <= len(x) and tile > 0
    scores = q.new_empty((len(q), 0))
    ids = torch.empty((len(q), 0), device=q.device, dtype=torch.long)
    for start in range(0, len(x), tile):
        block = x[start:start+tile]
        s, j = (q @ block.T).topk(min(k, len(block)), dim=1)
        pool = torch.cat([scores, s], dim=1)
        candidates = torch.cat([ids, j+start], dim=1)
        scores, pos = pool.topk(min(k, pool.size(1)), dim=1)
        ids = candidates.gather(1, pos)
    return scores, ids

if __name__ == "__main__":
    q = torch.tensor([[1.,0.],[0.,1.]])
    x = torch.tensor([[2.,0.],[0.,3.],[1.,1.]])
    print("scores and ids", search(q,x,2,2))
    torch.manual_seed(0)
    for b in [1,8]:
        for n in [17,4097]:
            for d in [3,128,257]:
                q, x = torch.randn(b,d), torch.randn(n,d)
                full = q @ x.T
                for k in [1,5]:
                    s, i = search(q,x,k,256)
                    torch.testing.assert_close(s,full.topk(k).values,rtol=1e-4,atol=1e-4)
                    torch.testing.assert_close(s,full.gather(1,i),rtol=1e-4,atol=1e-4)
                    assert all(len(set(row)) == k for row in i.tolist())
    print("PASS 24 cases")
