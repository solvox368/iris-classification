"""Iris Flower Classification - reproducible beginner ML project."""
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
OUT=Path("outputs"); OUT.mkdir(exist_ok=True)
data=load_iris(as_frame=True); X,y=data.data,data.target
# Explore the data visually.
for name, group in X.assign(species=y.map(dict(enumerate(data.target_names)))).groupby("species"):
    plt.scatter(group["petal length (cm)"],group["petal width (cm)"],label=name)
plt.xlabel("Petal length (cm)"); plt.ylabel("Petal width (cm)"); plt.legend(); plt.title("Iris petal measurements"); plt.tight_layout(); plt.savefig(OUT/"iris_scatter_plot.png",dpi=160); plt.close()
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.20,random_state=42,stratify=y)
model=Pipeline([("scaler",StandardScaler()),("classifier",LogisticRegression(max_iter=1000,random_state=42))])
model.fit(X_train,y_train); pred=model.predict(X_test)
print(f"Test accuracy: {accuracy_score(y_test,pred):.3f}")
print(classification_report(y_test,pred,target_names=data.target_names))
ConfusionMatrixDisplay.from_predictions(y_test,pred,display_labels=data.target_names,cmap="Blues"); plt.tight_layout(); plt.savefig(OUT/"confusion_matrix.png",dpi=160); plt.close()
import joblib; joblib.dump(model,OUT/"iris_classifier.joblib")
