import os
import pandas as pd
from sklearn.metrics import f1_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED_PATH = os.path.join(BASE_DIR, "results", "predictions.csv")

df = pd.read_csv(PRED_PATH, encoding="utf-8")
n = len(df)
corr_a = int((df["gold_label"] == df["pred_A_mnb"]).sum())
corr_b = int((df["gold_label"] == df["pred_B_lr"]).sum())

acc_a = corr_a / n * 100
acc_b = corr_b / n * 100
f1_a = f1_score(df["gold_label"], df["pred_A_mnb"], average="macro")
f1_b = f1_score(df["gold_label"], df["pred_B_lr"], average="macro")

print(f"Всего тестовых примеров: {n}")
print(f"Вариант А (MNB): {corr_a}/{n} = {acc_a:.2f}%, Macro-F1 = {f1_a:.4f}")
print(f"Вариант Б (LR):  {corr_b}/{n} = {acc_b:.2f}%, Macro-F1 = {f1_b:.4f}")
print(f"Разница (Б - А): {acc_b - acc_a:+.2f} п.п. (Macro-F1: {f1_b - f1_a:+.4f})")

print("\nПримеры, где хотя бы один метод ошибся:")
errs = df[(df["correct_A"] == 0) | (df["correct_B"] == 0)]
for _, r in errs.iterrows():
    print(f"{r['id']} | gold={r['gold_label']} | A={r['pred_A_mnb']} | B={r['pred_B_lr']} | {r['text']}")
