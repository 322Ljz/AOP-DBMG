"""Frozen sample identities and the six production model inputs."""
import csv
from pathlib import Path
from dataclasses import dataclass
import torch
from torch.utils.data import Dataset
from .atom_feature import sequence_to_gcn_inputs

AMINO_ACIDS = 'ACDEFGHIKLMNPQRSTVWY'
RESIDUE_TO_IDX = {aa: i for i, aa in enumerate(['[PAD]', '[CLS]', '[SEP]', *AMINO_ACIDS])}
INPUT_KEYS = ('input_ids', 'structure_features', 'structure_adjs', 'sequence_mask', 'residue_mask', 'atom_mask')

@dataclass
class Peptide:
    sample_id: str
    sequence: str
    label: int = 0
    sources: str = ''

    @property
    def header(self):
        return self.sample_id + '|' + str(self.label)

def read_samples(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    records = [Peptide(r['sample_id'], r['sequence'], int(r.get('label', r.get('original_label', 0))), r.get('sources', r.get('source', ''))) for r in rows]
    if len({r.sample_id for r in records}) != len(records):
        raise ValueError('Duplicate sample_id')
    return records

class PeptideDataset(Dataset):
    """No truncation. Atom identity comes from templates, never feature values."""
    def __init__(self, records, max_len=50):
        self.records = list(records)
        self.max_len = max_len
        self.inputs = []
        for r in self.records:
            if not r.sequence or set(r.sequence) - set(AMINO_ACIDS) or len(r.sequence) > max_len:
                raise ValueError(f'Invalid standard peptide or length: {r.sample_id}')
            n = len(r.sequence)
            ids = [1] + [RESIDUE_TO_IDX[a] for a in r.sequence] + [0] * (max_len - n)
            features, adjs, atom_mask = sequence_to_gcn_inputs(r.sequence, max_len)
            self.inputs.append(dict(input_ids=ids, sequence_mask=[True]*(n+1)+[False]*(max_len-n), residue_mask=[True]*n+[False]*(max_len-n), structure_features=features, structure_adjs=adjs, atom_mask=atom_mask))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        x = self.inputs[index]
        result = {key: torch.tensor(value, dtype=torch.long if key=='input_ids' else torch.float32 if key in ('structure_features','structure_adjs') else torch.bool) for key,value in x.items()}
        record = self.records[index]
        result.update(index=index, label=torch.tensor(record.label,dtype=torch.long), header=record.header, sequence=record.sequence, sample_id=record.sample_id)
        return result

def model_inputs(batch, device):
    return {key: batch[key].to(device) for key in INPUT_KEYS}
