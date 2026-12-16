"""Frozen AOP-DBMG: packed sequence and residue-chemical graph branches."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for peptide tokens."""

    def __init__(self, d_model: int, dropout: float = 0.3, max_len: int = 51):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[: x.size(0), :]
        return self.dropout(x)

class EmbeddingLayer(nn.Module):
    """Embedding modules; packed recurrence is executed by SequenceBranch."""

    def __init__(self, vocab_size: int, d_model: int, dropout: float, token_max_len: int):
        super().__init__()
        self.src_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = PositionalEncoding(
            d_model,
            dropout=dropout,
            max_len=token_max_len,
        )

        self.bi_lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )

class GraphConvolution(nn.Module):
    """Basic GCN layer: H' = A_norm H W."""

    def __init__(self, in_features: int, out_features: int, dropout: float = 0.3):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.norm = nn.LayerNorm(out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x:
            Atom features, shape = (batch_residue, num_atoms, in_features)
        adj:
            Normalized adjacency, shape = (batch_residue, num_atoms, num_atoms)
        """
        x = torch.bmm(adj, x)
        x = self.linear(x)
        x = self.norm(x)
        x = F.gelu(x)
        x = self.dropout(x)
        return x

class ResidueGCNEncoder(nn.Module):
    """GCN encoder for one residue-level atom graph."""

    def __init__(
        self,
        atom_feature_dim: int = 21,
        hidden_dim: int = 128,
        residue_dim: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.gcn1 = GraphConvolution(atom_feature_dim, hidden_dim, dropout)
        self.gcn2 = GraphConvolution(hidden_dim, hidden_dim, dropout)
        self.gcn3 = GraphConvolution(hidden_dim, residue_dim, dropout)

        self.output_norm = nn.LayerNorm(residue_dim)

    def forward(self, atom_features: torch.Tensor, adj: torch.Tensor, atom_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Parameters
        ----------
        atom_features:
            shape = (batch_residue, num_atoms, atom_feature_dim)
        adj:
            shape = (batch_residue, num_atoms, num_atoms)

        Returns
        -------
        residue_embedding:
            shape = (batch_residue, residue_dim)
        """
        h = self.gcn1(atom_features, adj)
        h = self.gcn2(h, adj)
        h = self.gcn3(h, adj)

        valid_residue = None
        if atom_mask is not None:
            atom_mask = atom_mask.to(device=h.device, dtype=torch.bool)
            valid_residue = atom_mask.any(dim=1)
            h = h.masked_fill(~atom_mask.unsqueeze(-1), torch.finfo(h.dtype).min)

        h = torch.max(h, dim=1).values
        h = torch.nan_to_num(h, nan=0.0, posinf=20.0, neginf=-20.0)
        if valid_residue is not None:
            h = h.masked_fill(~valid_residue.unsqueeze(-1), 0.0)
        h = self.output_norm(h)
        return h

class ModulatedGatedFusion(nn.Module):
    """Modulated gated fusion for sequence and structure branch outputs."""

    def __init__(self, dim: int):
        super().__init__()
        self.joint_mlp = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Linear(dim, dim * 2),
            nn.Sigmoid(),
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, seq_feat: torch.Tensor, struct_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        joint_ctx = torch.cat([seq_feat, struct_feat], dim=-1)
        gates = self.joint_mlp(joint_ctx)
        gate_seq, gate_struct = torch.split(gates, seq_feat.size(-1), dim=-1)
        return self.norm1(seq_feat + seq_feat * gate_seq), self.norm2(struct_feat + struct_feat * gate_struct)

def preserve_initialization_stream(dim):
    """Retain the discarded initialization draws needed for accepted seed states."""
    for _ in range(2):
        nn.Linear(dim, dim)  # historical output projection initialization
        nn.init.xavier_uniform_(torch.empty(3 * dim, dim))
        nn.Linear(dim, 2 * dim)
        nn.Linear(2 * dim, dim)

def masked_max(x, mask):
    x = x.masked_fill(~mask.bool().unsqueeze(-1), torch.finfo(x.dtype).min)
    return torch.nan_to_num(x.max(dim=1).values, nan=0., posinf=20., neginf=-20.)

class SequenceBranch(nn.Module):
    """Token/position embedding, two packed BiLSTM layers, MSConv and pooling."""
    def __init__(self, dropout=.3, max_len=50):
        super().__init__()
        self.emb = EmbeddingLayer(23, 256, dropout, max_len+1)
        preserve_initialization_stream(256)
        self.ms_convs = nn.ModuleList([nn.Conv1d(256,256,k,padding=k//2) for k in (1,3,5)])
        self.ms_norm = nn.LayerNorm(256)
        self.fc = nn.Sequential(nn.Linear(256,128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128,64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64,256))

    def forward(self, input_ids, sequence_mask):
        mask = sequence_mask.bool()
        x = self.emb.src_emb(input_ids)
        x = self.emb.pos_emb(x.transpose(0,1)).transpose(0,1)
        packed = pack_padded_sequence(x,mask.sum(1).cpu(),batch_first=True,enforce_sorted=False)
        packed,_ = self.emb.bi_lstm(packed)
        x,_ = pad_packed_sequence(packed,batch_first=True,total_length=input_ids.size(1))
        x = x.masked_fill(~mask.unsqueeze(-1),0.)
        outputs = [F.gelu(conv(x.transpose(1,2))) for conv in self.ms_convs]
        x = self.ms_norm(x+sum(outputs).transpose(1,2)/3.)
        x = x.masked_fill(~mask.unsqueeze(-1),0.)
        return self.fc(masked_max(x,mask))

class StructuralGCN(nn.Module):
    """Independent residue templates, then masked peptide-context convolutions."""
    def __init__(self, dropout=.3):
        super().__init__()
        self.residue_gcn = ResidueGCNEncoder(21,128,256,dropout)
        self.sequence_context = nn.Sequential(nn.Conv1d(256,256,3,padding=1),nn.BatchNorm1d(256),nn.GELU(),nn.Dropout(dropout),nn.Conv1d(256,256,3,padding=1),nn.BatchNorm1d(256),nn.GELU(),nn.Dropout(dropout))
        self.output_norm = nn.LayerNorm(256)

    def context(self, residues, mask):
        x = residues.masked_fill(~mask.unsqueeze(-1),0.).transpose(1,2)
        for layer in self.sequence_context:
            if isinstance(layer,nn.BatchNorm1d):
                valid = x.transpose(1,2)[mask]
                if layer.training and layer.track_running_stats:
                    layer.num_batches_tracked.add_(1)
                factor = layer.momentum if layer.momentum is not None else 1./float(layer.num_batches_tracked)
                valid = F.batch_norm(valid,layer.running_mean,layer.running_var,layer.weight,layer.bias,layer.training or not layer.track_running_stats,factor,layer.eps)
                rebuilt = torch.zeros_like(x.transpose(1,2))
                rebuilt[mask] = valid
                x = rebuilt.transpose(1,2)
            else:
                x = layer(x)
            x = x.masked_fill(~mask.unsqueeze(1),0.)
        return self.output_norm(masked_max(x.transpose(1,2),mask))

    def forward(self, graph, adj, residue_mask, atom_mask):
        mask = residue_mask.bool()
        b,l,a,d = graph.shape
        graph = graph.masked_fill(~mask[:,:,None,None],0.)
        adj = adj.masked_fill(~mask[:,:,None,None],0.)
        atom_mask = atom_mask.bool() & mask.unsqueeze(-1)
        graph = graph.masked_fill(~atom_mask.unsqueeze(-1),0.)
        adj = adj.masked_fill(~(atom_mask.unsqueeze(-1)&atom_mask.unsqueeze(-2)),0.)
        residues = self.residue_gcn(graph.reshape(b*l,a,d),adj.reshape(b*l,a,a),atom_mask=atom_mask.reshape(b*l,a)).reshape(b,l,-1)
        return self.context(residues,mask)

class AOPDMMG(nn.Module):
    """Final 2,422,978-parameter network with production state-dict names."""
    def __init__(self, dropout=.3, max_len=50):
        super().__init__()
        self.max_len = int(max_len)
        self.threshold = .5
        self.sequence_branch = SequenceBranch(dropout,max_len)
        self.structural_model = StructuralGCN(dropout)
        self.fusion = ModulatedGatedFusion(256)
        self.classifier = nn.Sequential(nn.Linear(512,512),nn.ReLU(),nn.Dropout(dropout),nn.Linear(512,2))

    def forward(self, input_ids, structure_features, structure_adjs, sequence_mask, residue_mask, atom_mask):
        s = self.sequence_branch(input_ids,sequence_mask)
        g = self.structural_model(structure_features,structure_adjs,residue_mask,atom_mask)
        s,g = self.fusion(s,g)
        return self.classifier(torch.cat([s,g],1))
