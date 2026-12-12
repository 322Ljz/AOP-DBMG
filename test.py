"""Evaluate the supplied model on the manuscript external test set."""
import torch
from settings import ROOT,CHECKPOINT
from src.dataset import read_samples
from src.utils import load_checkpoint,predict_logits,configure_runtime,verify_frozen_data,sha,csv_write
from src.metrics import metrics

def main():
    configure_runtime(1)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model,raw=load_checkpoint(CHECKPOINT,device)
    data=ROOT/'data/local/test2023_clean';verify_frozen_data(data)
    if raw.get('training_scope')=='all_samples_fresh':
        if sha(CHECKPOINT)!='3aa1904c9d59fa75f04a663a64e6d3b84ac9b333df86341da59087e2c60f29dd':
            raise ValueError('Unrecognized manuscript checkpoint')
    elif not (raw.get('training_scope')=='ALL_DATA' and raw.get('dataset')=='combined_rebuilt' and sorted(raw.get('train_indices',[]))==list(range(3397)) and raw.get('data_sha256')==sha(ROOT/'data/local/combined_rebuilt/samples.csv')):
        raise ValueError('A complete Combined checkpoint is required')
    records=read_samples(data/'samples.csv');logits=predict_logits(model,records,16,device)
    probabilities=torch.softmax(logits.to(device),1)[:,1].cpu().tolist()
    rows=[dict(sample_id=r.sample_id,sequence=r.sequence,true_label=r.label,probability=p,pred_label=int(p>=.5)) for r,p in zip(records,probabilities)]
    report=dict(dataset='External',n=len(records),positive_n=sum(r.label for r in records),negative_n=sum(r.label==0 for r in records),**metrics([r.label for r in records],probabilities))
    csv_write(ROOT/'outputs/external/predictions.csv',rows)
    csv_write(ROOT/'outputs/external/metrics.csv',[report])
    print(report)

if __name__=='__main__':main()
