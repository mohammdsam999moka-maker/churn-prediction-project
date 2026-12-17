# Final comparison of the models.
# These cells run in notebooks/churn_project_final.ipynb, after all the model sections,
# because they use the `results` list that every model section fills.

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

# SVM is considered the best model as it has the highest F1 and Recall, so it finds the most churners.
# We did not choose XGBoost even though it has the best accuracy and ROC-AUC, because it finds almost no churners (Recall 0.02).
# Logistic Regression behaves like XGBoost: good ROC-AUC, but it finds almost no churners with the default threshold (Recall 0.007).
# The trade-off of the SVM is that the precision is low (it has some false alarms).
# Naive Bayes has the lowest ROC-AUC.
# If the goal is to rank customers by risk, XGBoost is the better choice.
