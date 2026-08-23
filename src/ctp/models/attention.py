"""Which atoms AttentiveFP builds a molecule's representation from.

`AttentiveFP.forward` does not return attention weights. But its molecule-readout
layer, `mol_conv`, is a `GATConv` whose edge list runs from every atom to its own
molecule — so that layer's attention is precisely a distribution over the atoms, and
`GATConv` will hand it over when asked.

`forward_with_attention` therefore mirrors the published forward pass, asking
`mol_conv` for its weights on the way through. That mirroring is the fragile part:
it depends on library internals, so a test pins it against the official forward.

What the numbers mean: this attention shapes the molecule's embedding. It is not
conditioned on the predicted class, so it answers "which atoms did the model read
this molecule from", not "which atoms made it answer bitter".
"""

from __future__ import annotations

import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.nn import global_add_pool

from ctp.models.gnn import DEVICE
from ctp.openmp import single_threaded


def forward_with_attention(
    model, x: Tensor, edge_index: Tensor, edge_attr: Tensor, batch: Tensor
) -> tuple[Tensor, list[Tensor]]:
    """AttentiveFP's forward pass, additionally returning per-timestep atom attention.

    Mirrors `torch_geometric.nn.models.AttentiveFP.forward` (PyG 2.8.0). The
    accompanying test asserts the logits match the official implementation, so a
    library change surfaces as a test failure rather than as wrong pictures.

    This is a manually inlined AttentiveFP forward pass, so — like the single
    `model(...)` call it mirrors elsewhere in this project — it is itself the
    multi-threaded torch kernel dispatch and a crash site under this project's
    OpenMP conflict (see `ctp.openmp.single_threaded`'s docstring), hence the
    whole computation below is scoped, not just some piece of it.
    """
    with single_threaded():
        x = F.leaky_relu_(model.lin1(x))

        h = F.elu_(model.gate_conv(x, edge_index, edge_attr))
        h = F.dropout(h, p=model.dropout, training=model.training)
        x = model.gru(h, x).relu_()

        for conv, gru in zip(model.atom_convs, model.atom_grus):
            h = F.elu(conv(x, edge_index))
            h = F.dropout(h, p=model.dropout, training=model.training)
            x = gru(h, x).relu()

        # Molecule readout: one edge from each atom to the molecule it belongs to.
        row = torch.arange(batch.size(0), device=batch.device)
        readout_edge_index = torch.stack([row, batch], dim=0)

        out = global_add_pool(x, batch).relu_()
        attentions: list[Tensor] = []
        for _ in range(model.num_timesteps):
            h, (_, alpha) = model.mol_conv(
                (x, out), readout_edge_index, return_attention_weights=True
            )
            attentions.append(alpha)
            h = F.dropout(F.elu_(h), p=model.dropout, training=model.training)
            out = model.mol_gru(h, out).relu_()

        out = F.dropout(out, p=model.dropout, training=model.training)
        return model.lin2(out), attentions


@torch.no_grad()
def atom_attention(model, data: Data, device: str = DEVICE) -> np.ndarray:
    """Per-atom attention for a single molecule, averaged over readout timesteps.

    `forward_with_attention` scopes its own forward pass, but the reduction below
    (`torch.stack`/`.mean`) is itself torch work run after that call returns, so it
    needs the same guard for the same reason (see `ctp.openmp.single_threaded`'s
    docstring).
    """
    model = model.to(device).eval()

    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    edge_attr = data.edge_attr.to(device)
    batch = torch.zeros(x.shape[0], dtype=torch.int64, device=device)

    # `forward_with_attention` scopes its own forward pass, so it is not re-wrapped
    # here.
    _, attentions = forward_with_attention(model, x, edge_index, edge_attr, batch)

    with single_threaded():
        stacked = torch.stack([alpha.view(-1) for alpha in attentions])
        scores = stacked.mean(dim=0).cpu().numpy()

    total = scores.sum()
    if total <= 0:
        return np.full(x.shape[0], 1.0 / x.shape[0])
    return scores / total


def draw_molecule_with_attention(
    smiles: str, attention: np.ndarray, size: tuple[int, int] = (400, 300)
) -> Image.Image:
    """Draw the molecule with atoms shaded in proportion to their attention."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"could not parse SMILES: {smiles!r}")

    peak = float(attention.max()) or 1.0
    highlight = {}
    radii = {}
    for atom in range(mol.GetNumAtoms()):
        share = float(attention[atom]) / peak
        highlight[atom] = (1.0, 1.0 - 0.85 * share, 1.0 - 0.85 * share)
        radii[atom] = 0.3 + 0.3 * share

    drawer = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        mol,
        highlightAtoms=list(range(mol.GetNumAtoms())),
        highlightAtomColors=highlight,
        highlightAtomRadii=radii,
    )
    drawer.FinishDrawing()
    return Image.open(io.BytesIO(drawer.GetDrawingText()))
