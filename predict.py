"""Predict the peptides listed in data/predict_input.csv."""
import torch
from settings import ROOT,CHECKPOINT,INPUT_CSV
from src.dataset import read_samples
from src.utils import configure_runtime,load_checkpoint,predict_logits,csv_write

def main():
    configure_runtime(1);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model,_=load_checkpoint(CHECKPOINT,device);records=read_samples(INPUT_CSV)
    logits=predict_logits(model,records,64,device);p=torch.softmax(logits.to(device),1)[:,1].cpu().tolist()
    csv_write(ROOT/'outputs/predictions.csv',[dict(sample_id=r.sample_id,sequence=r.sequence,probability=x,pred_label=int(x>=.5)) for r,x in zip(records,p)])
    print('Predictions saved to outputs/predictions.csv')

if __name__=='__main__':main()
