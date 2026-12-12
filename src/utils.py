"""Small I/O, randomness, batching and strict checkpoint helpers."""
import csv,hashlib,os,random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset,RandomSampler,BatchSampler
from .dataset import model_inputs
from .metrics import metrics

ROOT=Path(__file__).resolve().parents[1]

def path(value):
    p=Path(value)
    return p if p.is_absolute() else ROOT/p

def csv_write(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def seed_everything(seed):
    os.environ['PYTHONHASHSEED']=str(seed)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.cuda.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False

def verify_frozen_data(directory,samples_path=None):
    from .dataset import read_samples
    directory=Path(directory)
    with (ROOT/'data/files.csv').open(encoding='utf-8-sig',newline='') as f:
        entries=[r for r in csv.DictReader(f) if r['dataset']==directory.name]
    if not entries:raise ValueError('Unknown data view')
    for r in entries:
        if sha(directory/r['file'])!=r['sha256']:raise ValueError('Frozen file changed: '+r['file'])
    if samples_path is not None and sha(samples_path)!=next(r['sha256'] for r in entries if r['file']=='samples.csv'):raise ValueError('Sample identity differs')
    records=read_samples(directory/'samples.csv');first=entries[0]
    assert len(records)==int(first['n']) and sum(r.label for r in records)==int(first['positive'])
    return dict(dataset=directory.name,n=len(records),labels={'1':sum(r.label for r in records),'0':sum(r.label==0 for r in records)})


def configure_runtime(threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=False

class MergeSingletonBatchSampler:
    """Keep the sampler order; merge the final singleton, never drop or repeat."""
    def __init__(self,sampler,batch_size):
        self.base=BatchSampler(sampler,batch_size,drop_last=False)
    def __iter__(self):
        pending=None
        for batch in self.base:
            if len(batch)==1 and pending is not None:
                yield pending+batch;pending=None
            else:
                if pending is not None:yield pending
                pending=batch
        if pending is not None:yield pending
    def __len__(self):
        n=len(self.base.sampler);b=self.base.batch_size
        return len(self.base)-int(n>b and n%b==1)

def training_loader(dataset,indices,batch_size):
    subset=Subset(dataset,indices)
    merge=len(indices)>batch_size and len(indices)%batch_size==1
    if merge:
        return DataLoader(subset,batch_sampler=MergeSingletonBatchSampler(RandomSampler(subset),batch_size)),True
    return DataLoader(subset,batch_size=batch_size,shuffle=True,drop_last=False),False

def run_epoch(model,loader,device,optimizer=None,threshold=.5,gradient_clip_norm=1.):
    model.train(optimizer is not None)
    losses=[];labels=[];probs=[];indices=[];max_grad=0.;steps=0
    for batch in loader:
        if any(not torch.isfinite(batch[k]).all() for k in ('structure_features','structure_adjs')):
            raise FloatingPointError('Nonfinite graph input')
        if optimizer is not None:optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(optimizer is not None):
            logits=model(**model_inputs(batch,device))
            if not torch.isfinite(logits).all():raise FloatingPointError('Nonfinite logits')
            loss=torch.nn.functional.cross_entropy(logits,batch['label'].to(device))
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            if optimizer is not None:
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),gradient_clip_norm,error_if_nonfinite=True)
                max_grad=max(max_grad,float(norm));optimizer.step();steps+=1
        losses.extend([float(loss.detach())]*len(batch['label']))
        labels.extend(batch['label'].tolist())
        probs.extend(torch.softmax(logits.detach(),1)[:,1].cpu().tolist())
        indices.extend(batch['index'].tolist())
    return dict(loss=float(np.mean(losses)),metrics=metrics(labels,probs,threshold),labels=labels,probabilities=probs,indices=indices,max_preclip_grad_norm=max_grad,optimizer_steps=steps)

def predict_logits(model,records,batch_size,device,max_len=None):
    from .dataset import PeptideDataset
    if max_len is None:max_len=model.max_len
    if max_len!=model.max_len:raise ValueError('Input length configuration differs from checkpoint')
    loader=DataLoader(PeptideDataset(records,max_len),batch_size=batch_size,shuffle=False)
    model.eval();outputs=[]
    with torch.inference_mode():
        for batch in loader:outputs.append(model(**model_inputs(batch,device)).cpu())
    result=torch.cat(outputs)
    if not torch.isfinite(result).all():raise FloatingPointError('Nonfinite logits')
    return result

def load_checkpoint(checkpoint,device):
    from .model import AOPDMMG
    raw=torch.load(checkpoint,map_location=device,weights_only=True)
    cfg=raw.get('public_config',raw.get('config',{}))
    dropout=cfg.get('dropout',cfg.get('model',{}).get('dropout',.3))
    max_len=cfg.get('max_len',cfg.get('data',{}).get('max_len',50))
    threshold=cfg.get('threshold',cfg.get('training',{}).get('threshold',.5))
    if threshold!=.5:raise ValueError('Checkpoint decision threshold is not the frozen0.5')
    if raw.get('model_id','AOP-DMMG')!='AOP-DMMG':raise ValueError('Unexpected model identity')
    model=AOPDMMG(dropout=dropout,max_len=max_len).to(device)
    model.threshold=threshold
    model.load_state_dict(raw['model_state_dict'],strict=True)
    return model,raw
