import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

def compute_eer(y_true, scores):
    fpr, tpr, _ = roc_curve(y_true, scores)
    fnr = 1 - tpr
    eer = fpr[np.argmin(np.abs(fnr - fpr))]
    return eer

# Dummy example (replace with real scores)
y_true = np.array([1, 1, 0, 0])
scores = np.array([0.9, 0.85, 0.3, 0.2])

eer = compute_eer(y_true, scores)
print("EER:", eer)

plt.hist(scores[y_true == 1], alpha=0.6, label="Genuine")
plt.hist(scores[y_true == 0], alpha=0.6, label="Impostor")
plt.legend()
plt.show()
