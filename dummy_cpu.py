import os
import torch
import torch.distributed as dist

rank = int(os.environ["RANK"])
world_size = int(os.environ["WORLD_SIZE"])
dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

tensor = torch.ones(2) * (rank + 1)

print(f"[CPU] rank={rank}, tensor before all_reduce={tensor.tolist()}")

dist.all_reduce(tensor)
print(f"[CPU] rank={rank}, tensor after all_reduce={tensor.tolist()}")

dist.destroy_process_group()
