import os
import pandas as pd
import skops.io as sio
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, ConfusionMatrixDisplay, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from datetime import datetime
import logging

base_dir=os.getcwd()
log_filename = datetime.now().strftime("app_log_%Y-%m-%d_%H-%M-%S.log")
log_path=os.path.join(base_dir,"SharedFolder","Logfile",log_filename)

logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", \
                    filename=log_path,style="%",datefmt="%Y-%m-%d %H:%M",level=logging.INFO)

datasetpath=os.path.join(base_dir,"SharedFolder","Data","drug.csv")
drug_df = pd.read_csv(datasetpath)
logging.info("CSV file loaded ..... ")
drug_df = drug_df.sample(frac=1, random_state=42)  # shuffle

X = drug_df.drop("Drug", axis=1).values
y = drug_df["Drug"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=125 
)
logging.info("train test split done....")

# ============                ============
# ============ Build Pipeline ============
cat_col = [1, 2, 3]
num_col = [0, 4]

transform = ColumnTransformer(
    [
        ("encoder", OrdinalEncoder(), cat_col),
        ("num_imputer", SimpleImputer(strategy="median"), num_col),
        ("num_scaler", StandardScaler(), num_col),
    ],
    remainder="passthrough"
)

pipe = Pipeline(
    steps=[
        ("preprocessing", transform),
        ("model", RandomForestClassifier(n_estimators=10, random_state=125)),
    ]
)

logging.info("pipline created")
# ============ Train Model ============
pipe.fit(X_train, y_train)
logging.info("Model training started")

# ============ Evaluate ============
predictions = pipe.predict(X_test)
logging.info("Prediction Done and Model Trainind Done")
accuracy = accuracy_score(y_test, predictions)
f1 = f1_score(y_test, predictions, average="macro")

print(f"Accuracy: {accuracy:.2f}, F1 Score: {f1:.2f}")
filename="model_results.png"

imgpath=os.path.join(base_dir,"SharedFolder","Result",filename)
# Save confusion matrix plot
cm = confusion_matrix(y_test, predictions, labels=pipe.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=pipe.classes_)
disp.plot()
plt.savefig(imgpath, dpi=120)
plt.close()
filename="metrics.txt"
matpath=os.path.join(base_dir,"SharedFolder","Result",filename)
# Write metrics to file
with open(matpath, "w") as outfile:
    outfile.write(f"Accuracy = {round(accuracy, 2)}, F1 Score = {round(f1, 2)}\n")

filename="drug_pipeline.skops"
modelpath=os.path.join(base_dir,"SharedFolder","Model",filename)
# Save model
sio.dump(pipe, modelpath)
logging.info("model is written to directory")
