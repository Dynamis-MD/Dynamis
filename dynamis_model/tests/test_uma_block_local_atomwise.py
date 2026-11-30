"""_block_local_atomwise (node-side work of an eSCNMD block on the owned rows only) vs fairchem's eSCNMD_Block.forward.

CPU test: the block's sub-modules are replaced by small deterministic stand-ins with the same row structure
(norm_1 / norm_2 / atom_wise act per row, edge_wise gathers from edge sources and scatters into edge targets), so
the comparison exercises fairchem's real forward code without loading a checkpoint.
"""
import pytest
import torch
from torch import nn

pytest.importorskip("fairchem.core.models.uma.escn_md_block")
from fairchem.core.models.uma.escn_md_block import eSCNMD_Block  # noqa: E402

from dynamis_model.nnp.uma import _block_local_atomwise  # noqa: E402


class _RowNorm(nn.Module):
    def forward(self, x):
        return x / (x.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-6).sqrt()


class _AtomWise(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.lin = nn.Linear(c, c)

    def forward(self, x):
        return torch.tanh(self.lin(x))


class _EdgeWise(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.lin = nn.Linear(c, c)

    def forward(self, x, x_edge, edge_index, wigner, wigner_inv_envelope, total_atoms_across_gp_ranks,
                scatter_target=None, gp_ctx=None, node_offset=0):
        src, tgt = edge_index
        tgt = tgt if scatter_target is None else scatter_target
        msg = self.lin(x[src]) * x_edge[:, None, :]
        return torch.zeros_like(x).index_add_(0, tgt, msg)


def _block(c):
    blk = eSCNMD_Block.__new__(eSCNMD_Block)
    nn.Module.__init__(blk)
    blk.norm_1, blk.norm_2 = _RowNorm(), _RowNorm()
    blk.edge_wise, blk.atom_wise = _EdgeWise(c), _AtomWise(c)
    return blk


@pytest.mark.parametrize("sys_emb", [False, True])
def test_block_local_atomwise_matches_forward_on_owned_rows(sys_emb):
    torch.manual_seed(0)
    n_local, n_ghost, m, c, e = 12, 7, 9, 8, 60
    n = n_local + n_ghost
    blk = _block(c).double()
    x = torch.randn(n, m, c, dtype=torch.float64)
    src = torch.randint(0, n, (e,))
    tgt = torch.randint(0, n_local, (e,))          # targets are owned rows (ghost-target edges filtered)
    edge_index = torch.stack([src, tgt])
    x_edge = torch.randn(e, c, dtype=torch.float64)
    sys_node_embedding = torch.randn(1, c, dtype=torch.float64) if sys_emb else None
    kw = dict(scatter_target=tgt)

    ref = eSCNMD_Block.forward(blk, x.clone(), x_edge, edge_index, None, None, n,
                               sys_node_embedding=sys_node_embedding, **kw)
    out = _block_local_atomwise(blk, x.clone(), n_local, x_edge, edge_index, None, None, n,
                                sys_node_embedding=sys_node_embedding, **kw)
    assert out.shape == ref.shape
    torch.testing.assert_close(out[:n_local], ref[:n_local], rtol=1e-12, atol=1e-12)
    assert torch.equal(out[n_local:], x[n_local:])   # ghost rows keep the block input


def test_block_local_atomwise_gradient_owned_rows():
    torch.manual_seed(1)
    n_local, n_ghost, m, c, e = 10, 5, 4, 6, 40
    n = n_local + n_ghost
    blk = _block(c).double()
    x = torch.randn(n, m, c, dtype=torch.float64)
    edge_index = torch.stack([torch.randint(0, n, (e,)), torch.randint(0, n_local, (e,))])
    x_edge = torch.randn(e, c, dtype=torch.float64)
    kw = dict(scatter_target=edge_index[1])
    xa, xb = x.clone().requires_grad_(), x.clone().requires_grad_()
    eSCNMD_Block.forward(blk, xa, x_edge, edge_index, None, None, n, **kw)[:n_local].sum().backward()
    _block_local_atomwise(blk, xb, n_local, x_edge, edge_index, None, None, n, **kw)[:n_local].sum().backward()
    torch.testing.assert_close(xb.grad, xa.grad, rtol=1e-12, atol=1e-12)
