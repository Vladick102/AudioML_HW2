import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, average_precision_score, log_loss

def evaluate_all_metrics(y_true, y_pred, threshold=0.5):
    """
    y_true: [N, 234] - binary matrix
    y_pred: [N, 234] - probabilities (after Sigmoid, 0 to 1)
    threshold: for F1-Score
    """
    results = {}
    present_classes = np.any(y_true > 0, axis=0)
    
    results['Competition_ROC_AUC'] = roc_auc_score(
        y_true[:, present_classes], 
        y_pred[:, present_classes], 
        average='macro'
    )
    
    y_pred_binary = (y_pred > threshold).astype(int)
    results['Macro_F1'] = f1_score(y_true, y_pred_binary, average='macro', zero_division=0)
    results['cmAP'] = average_precision_score(y_true[:, present_classes], y_pred[:, present_classes], average='macro')    
    results['LogLoss'] = log_loss(y_true.ravel(), y_pred.ravel())
    
    return results
