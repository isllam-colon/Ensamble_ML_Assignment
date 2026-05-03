# ── Imports
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix, roc_curve)
import warnings
warnings.filterwarnings('ignore')

#Load Dataset 
data = load_breast_cancer()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# ── 2. Train Models
rf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
gb = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                 max_depth=4, random_state=42)
rf.fit(X_train, y_train)
gb.fit(X_train, y_train)

# ── 3. Predictions
rf_pred = rf.predict(X_test);  gb_pred = gb.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:,1]
gb_prob = gb.predict_proba(X_test)[:,1]

# ── 4. Metrics
def print_metrics(name, pred, prob, true):
    print(f"\n{'='*40}")
    print(f"  {name}")
    print(f"{'='*40}")
    print(f"  Accuracy  : {accuracy_score(true, pred)*100:.2f}%")
    print(f"  Precision : {precision_score(true, pred)*100:.2f}%")
    print(f"  Recall    : {recall_score(true, pred)*100:.2f}%")
    print(f"  F1 Score  : {f1_score(true, pred)*100:.2f}%")
    print(f"  AUC       : {roc_auc_score(true, prob)*100:.2f}%")

print_metrics("Random Forest",     rf_pred, rf_prob, y_test)
print_metrics("Gradient Boosting", gb_pred, gb_prob, y_test)

# ── 5. Cross-Validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for model, name in [(rf, "Random Forest"), (gb, "Gradient Boosting")]:
    scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
    print(f"\n{name} CV: {scores.mean()*100:.2f}% ± {scores.std()*100:.2f}%")

# ── 6. Plot: Metric Comparison
metric_names = ["Accuracy", "Precision", "Recall", "F1", "AUC"]
rf_vals  = [accuracy_score(y_test,rf_pred), precision_score(y_test,rf_pred),
            recall_score(y_test,rf_pred),   f1_score(y_test,rf_pred),
            roc_auc_score(y_test,rf_prob)]
gb_vals  = [accuracy_score(y_test,gb_pred), precision_score(y_test,gb_pred),
            recall_score(y_test,gb_pred),   f1_score(y_test,gb_pred),
            roc_auc_score(y_test,gb_prob)]
rf_vals  = [v*100 for v in rf_vals]
gb_vals  = [v*100 for v in gb_vals]

x = np.arange(len(metric_names)); w = 0.35
fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(x-w/2, rf_vals, w, label="Random Forest",     color="#4361EE")
ax.bar(x+w/2, gb_vals, w, label="Gradient Boosting", color="#F72585")
ax.set_ylim(85, 102); ax.set_xticks(x); ax.set_xticklabels(metric_names)
ax.set_ylabel("Score (%)"); ax.set_title("Model Performance Comparison")
ax.legend(); ax.yaxis.grid(True, alpha=0.4)
plt.tight_layout(); plt.show()

# ── 7. Plot: Confusion Matrices
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, pred, title, col in zip(axes,
        [rf_pred, gb_pred],
        ["Random Forest", "Gradient Boosting"],
        ["#4361EE", "#F72585"]):
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt='d', ax=ax,
                cmap=sns.light_palette(col, as_cmap=True),
                xticklabels=["Malignant","Benign"],
                yticklabels=["Malignant","Benign"])
    ax.set_title(title); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
plt.tight_layout(); plt.show()

# ── 8. Plot: ROC Curves ───────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
for prob, col, name in [(rf_prob,"#4361EE","Random Forest"),
                         (gb_prob,"#F72585","Gradient Boosting")]:
    fpr, tpr, _ = roc_curve(y_test, prob)
    ax.plot(fpr, tpr, color=col, lw=2,
            label=f"{name} (AUC={roc_auc_score(y_test,prob)*100:.1f}%)")
ax.plot([0,1],[0,1],'--', color='gray')
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves"); ax.legend(); ax.yaxis.grid(True, alpha=0.4)
plt.tight_layout(); plt.show()

# ── 9. Plot: Feature Importances ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, model, col, title in zip(axes, [rf, gb],
                                   ["#4361EE","#F72585"],
                                   ["Random Forest","Gradient Boosting"]):
    idx = np.argsort(model.feature_importances_)[-12:]
    ax.barh(range(12), model.feature_importances_[idx], color=col, alpha=0.85)
    ax.set_yticks(range(12)); ax.set_yticklabels(data.feature_names[idx], fontsize=9)
    ax.set_title(f"{title} – Feature Importances")
plt.tight_layout(); plt.show()
