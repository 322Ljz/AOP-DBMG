"""Eight frozen classification metrics; AP is average_precision_score."""
import math
import numpy as np
from sklearn.metrics import accuracy_score,confusion_matrix,precision_score,f1_score,matthews_corrcoef,roc_auc_score,average_precision_score

METRICS=('ACC','SN','SP','Precision','F1','MCC','ROC_AUC','AP')

def metrics(y,p,threshold=.5):
    y=np.asarray(y,dtype=np.int64);p=np.asarray(p,dtype=float)
    if not np.isfinite(p).all() or (p<0).any() or (p>1).any():
        raise FloatingPointError('Invalid predicted probabilities; no clipping or imputation')
    if len(np.unique(y))!=2:
        raise ValueError('Eight-metric reporting requires both label classes')
    yp=(p>=threshold).astype(int)
    tn,fp,fn,tp=map(int,confusion_matrix(y,yp,labels=[0,1]).ravel())
    return dict(ACC=float(accuracy_score(y,yp)),SN=tp/(tp+fn),SP=tn/(tn+fp),Precision=float(precision_score(y,yp,zero_division=0)),F1=float(f1_score(y,yp,zero_division=0)),MCC=float(matthews_corrcoef(y,yp)),ROC_AUC=float(roc_auc_score(y,p)),AP=float(average_precision_score(y,p)),TP=tp,FN=fn,TN=tn,FP=fp)

def selection_score(m):
    return .30*m['ROC_AUC']+.30*((m['MCC']+1)/2)+.20*m['ACC']+.20*m['SN']

def wilson(k,n):
    z=1.959963984540054
    p=k/n;den=1+z*z/n;center=(p+z*z/(2*n))/den
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return center-half,center+half
