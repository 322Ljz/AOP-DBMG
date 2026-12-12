"""Train Combined or reproduce its published fixed cross-validation splits."""
import csv,statistics
import torch
from torch.utils.data import DataLoader,Subset
from settings import ROOT,TRAIN_MODE,DATASET
from src.config import CONFIG
from src.model import AOPDMMG
from src.dataset import read_samples,PeptideDataset
from src.metrics import metrics,selection_score,METRICS
from src.utils import configure_runtime,seed_everything,training_loader,run_epoch,verify_frozen_data,csv_write,sha

def main():
    cfg=CONFIG;assert TRAIN_MODE in ('full','cv')
    configure_runtime(cfg['full_threads'] if TRAIN_MODE=='full' else cfg['cv_threads'])
    directory=ROOT/'data/local'/DATASET;verify_frozen_data(directory)
    records=read_samples(directory/'samples.csv');ds=PeptideDataset(records,cfg['max_len'])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out=ROOT/'outputs'/('training' if TRAIN_MODE=='full' else 'cross_validation')
    if out.exists():raise FileExistsError('Preserve previous results: move the existing output directory before training again')
    if TRAIN_MODE=='cv':
        with (directory/'folds.csv').open(encoding='utf-8-sig',newline='') as f:membership=list(csv.DictReader(f))
        folds=[]
        for number in range(1,6):
            part={key:[int(r['index']) for r in membership if int(r['outer_fold'])==number and r['role']==role] for key,role in [('train_indices','train'),('val_indices','validation'),('test_indices','test')]}
            # Accepted membership files may name the held-out role evaluation.
            if not part['test_indices']:part['test_indices']=[int(r['index']) for r in membership if int(r['outer_fold'])==number and r['role']=='evaluation']
            assert set(part['train_indices'])|set(part['val_indices'])|set(part['test_indices'])==set(range(len(records)))
            assert not(set(part['train_indices'])&set(part['val_indices']) or set(part['train_indices'])&set(part['test_indices']) or set(part['val_indices'])&set(part['test_indices']))
            folds.append(dict(fold=number,**part))
    else:folds=[dict(fold='ALL_DATA',train_indices=list(range(len(records))))]
    out.mkdir(parents=True);history=[]
    for fold in folds:
        seed_everything(42);loader,_=training_loader(ds,fold['train_indices'],cfg['batch_size'])
        validation=DataLoader(Subset(ds,fold['val_indices']),batch_size=cfg['batch_size'],shuffle=False) if TRAIN_MODE=='cv' else None
        model=AOPDMMG(dropout=cfg['dropout'],max_len=cfg['max_len']).to(device)
        optimizer=torch.optim.Adam(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        limit=cfg['max_epochs'] if validation is not None else cfg['full_epochs'][DATASET]
        best=-2.;wait=0;checkpoint=out/(f"fold{fold['fold']}.pth" if validation is not None else 'combined.pth')
        for iteration in range(limit):
            tr=run_epoch(model,loader,device,optimizer,threshold=.5,gradient_clip_norm=1.)
            assert sorted(tr['indices'])==sorted(fold['train_indices'])
            if validation is not None:
                va=run_epoch(model,validation,device,threshold=.5);score=selection_score(va['metrics']);improved=score>best+1e-12
                if improved:best=score;wait=0
                else:wait+=1
            else:improved=iteration+1==limit
            history.append(dict(fold=fold['fold'],step=iteration+1,training_loss=tr['loss']))
            csv_write(out/'training_history.csv',history)
            if improved:torch.save(dict(model_state_dict=model.state_dict(),public_config=cfg,dataset=DATASET,training_scope='CV_TRAIN_ONLY' if validation is not None else 'ALL_DATA',train_indices=fold['train_indices'],data_sha256=sha(directory/'samples.csv')),checkpoint)
            if validation is not None and wait>=cfg['patience']:break
    # Evaluate held-out folds only once every checkpoint is fixed.
    if TRAIN_MODE=='cv':
        probabilities=[None]*len(records);fold_reports=[]
        for fold in folds:
            model.load_state_dict(torch.load(out/f"fold{fold['fold']}.pth",map_location=device,weights_only=True)['model_state_dict'],strict=True)
            result=run_epoch(model,DataLoader(Subset(ds,fold['test_indices']),batch_size=cfg['batch_size'],shuffle=False),device,threshold=.5)
            for i,p in zip(result['indices'],result['probabilities']):
                assert probabilities[i] is None;probabilities[i]=p
            fold_reports.append(dict(fold=fold['fold'],**result['metrics']))
        assert all(p is not None for p in probabilities)
        csv_write(out/'fold_metrics.csv',fold_reports)
        csv_write(out/'pooled_metrics.csv',[metrics([r.label for r in records],probabilities)])
        csv_write(out/'oof_predictions.csv',[dict(sample_id=r.sample_id,sequence=r.sequence,true_label=r.label,probability=p,pred_label=int(p>=.5)) for r,p in zip(records,probabilities)])
        csv_write(out/'fold_summary.csv',[dict(metric=k,mean=statistics.mean(r[k] for r in fold_reports),SD=statistics.stdev(r[k] for r in fold_reports)) for k in METRICS])
    print('Training completed:',out)

if __name__=='__main__':main()
