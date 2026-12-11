#SVM is considered the best model as it has the highest F1 and Recall, so it finds the most churners.
comparison = pd.DataFrame(results).round(4).sort_values("ROC-AUC", ascending=False)
comparison

import matplotlib.pyplot as plt

metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
comparison.set_index("Model")[metrics].T.plot(kind="bar", figsize=(9, 4.5), rot=0)
plt.title("Model comparison (test set)")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.legend(title="Model")
plt.tight_layout()
plt.show()
#SVM is consederd the best model as it has the best and highest score in(F1,Recall,ROC-AUC) so it find the most churns.
#we did not choose the XGboost even as it has the best accuracy becouse it finds almost no churns(Recall 0.02).
#but the trade off is that the precision is low(has some false alarms).
#the Naive Bayes is the worest.
#If the goal is to rank customers by risk, XGBoost is the better choice. 
