#!/usr/bin/env python3
"""
Regression test for ObjConLoss on events containing true particles with no hits.

Before the guard in util/obj_con_loss.py, such a particle made scatter_max
return an out-of-range index and training crashed with
"IndexError: index N is out of bounds for dimension 0 with size N"
(job 2122084, epoch 1). Real data hits this rarely, so the smoke test on the
mini dataset never triggers it; this test builds the case directly.

Loads obj_con_loss.py by path, so it needs only torch and torch_scatter.

Usage: python experimental/test_obj_con_loss.py
"""
import importlib.util
import pathlib
import torch

SRC = (pathlib.Path(__file__).resolve().parent.parent
       / "nugraph" / "nugraph" / "util" / "obj_con_loss.py")
spec = importlib.util.spec_from_file_location("obj_con_loss", SRC)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
loss_fn = mod.ObjConLoss()

torch.manual_seed(0)
x = torch.randn(10, 3)
f = torch.rand(10) * 0.9
y_i = torch.tensor([0, 0, 1, 1, 1, -1, -1, 3, 3, -1])  # particle 2 has no hits
e_h = torch.tensor([0, 1, 2, 3, 4, 7, 8])

# 4 true particles, particle 2 has no hit edges
with_empty = loss_fn(x, f, y_i, None, 4,
                     torch.stack((e_h, torch.tensor([0, 0, 1, 1, 1, 3, 3]))), None)
# same event with the hit-less particle removed (3 particles, renumbered)
reference = loss_fn(x, f, y_i, None, 3,
                    torch.stack((e_h, torch.tensor([0, 0, 1, 1, 1, 2, 2]))), None)
assert torch.allclose(with_empty, reference), (with_empty, reference)

# no particle has any hits -> zeros, no crash
none = loss_fn(x, f, y_i, None, 4, torch.empty(2, 0, dtype=torch.long), None)
assert torch.equal(none, torch.zeros(3)), none

print("PASS  obj_con_loss handles hit-less particles")
