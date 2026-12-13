import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, ConfusionMatrixDisplay
df=pd.read_csv("water_potability.csv")
print(df.shape, df.isna().sum(), df.duplicated().sum(), df.Potability.value_counts())
df=df.drop_duplicates().dropna(subset=["Potability"])
Path("results").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)
sns.countplot(data=df,x="Potability")
plt.savefig("results/class_distribution.png")
plt.close()
sns.heatmap(df.corr(),cmap="coolwarm")
plt.savefig("results/correlation.png")
plt.close()
X=df.drop(columns="Potability")
y=df.Potability
a,b,c,d=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
models={"Logistic Regression":make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),LogisticRegression(max_iter=1000)), "Decision Tree":make_pipeline(SimpleImputer(strategy="median"),DecisionTreeClassifier(random_state=42)), "Random Forest":make_pipeline(SimpleImputer(strategy="median"),RandomForestClassifier(random_state=42))}
rows=[]
for name,m in models.items():
    m.fit(a,c)
    p=m.predict(b)
    rows.append([name,accuracy_score(d,p),precision_score(d,p,zero_division=0),recall_score(d,p,zero_division=0),f1_score(d,p,zero_division=0)])
    ConfusionMatrixDisplay.from_predictions(d,p)
    plt.savefig("results/"+name+"_confusion.png")
    plt.close()
    joblib.dump(m,"models/"+name+".pkl")
    if hasattr(m[-1],"feature_importances_"):
        pd.Series(m[-1].feature_importances_,index=X.columns).sort_values().plot.barh()
        plt.tight_layout()
        plt.savefig("results/"+name+"_importance.png")
        plt.close()
scores=pd.DataFrame(rows,columns=["Model","Accuracy","Precision","Recall","F1"]).set_index("Model")
print(scores)
scores.to_csv("results/metrics.csv")
scores.plot.bar()
plt.tight_layout()
plt.savefig("results/comparison.png")
print("Sample prediction:",models["Random Forest"].predict(b.iloc[[0]]))
print("Not a substitute for laboratory water testing.")
