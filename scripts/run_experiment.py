import os
import sys
import numpy as np
import pandas as pd
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "dataset.csv")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

LABELS = ["delivery", "payment", "return", "tech"]
LABEL_RU = {
    "delivery": "Доставка",
    "payment": "Оплата",
    "return": "Возврат",
    "tech": "Техподдержка",
}

def main():
    df = pd.read_csv(DATA_PATH, encoding="utf-8")
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    # Общие условия: TF-IDF по униграммам и биграммам, словарь строится только по train
    vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2)
    X_train = vectorizer.fit_transform(train_df["text"])
    X_test = vectorizer.transform(test_df["text"])

    # Вариант А: мультиномиальный наивный Байес
    model_a = MultinomialNB(alpha=1.0)
    model_a.fit(X_train, train_df["label"])
    pred_a = model_a.predict(X_test)

    # Вариант Б: логистическая регрессия
    model_b = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    model_b.fit(X_train, train_df["label"])
    pred_b = model_b.predict(X_test)

    # Сохраняем предсказания по каждому тестовому обращению
    pred_df = test_df[["id", "text", "label"]].copy()
    pred_df = pred_df.rename(columns={"label": "gold_label"})
    pred_df["pred_A_mnb"] = pred_a
    pred_df["pred_B_lr"] = pred_b
    pred_df["correct_A"] = (pred_df["gold_label"] == pred_df["pred_A_mnb"]).astype(int)
    pred_df["correct_B"] = (pred_df["gold_label"] == pred_df["pred_B_lr"]).astype(int)
    pred_df.to_csv(os.path.join(RESULTS_DIR, "predictions.csv"), index=False, encoding="utf-8")

    # Сводные метрики
    n_test = len(pred_df)
    corr_a = int(pred_df["correct_A"].sum())
    corr_b = int(pred_df["correct_B"].sum())
    acc_a = corr_a / n_test
    acc_b = corr_b / n_test
    f1_a = f1_score(pred_df["gold_label"], pred_df["pred_A_mnb"], average="macro")
    f1_b = f1_score(pred_df["gold_label"], pred_df["pred_B_lr"], average="macro")

    p_a, r_a, f_a, _ = precision_recall_fscore_support(pred_df["gold_label"], pred_df["pred_A_mnb"], labels=LABELS)
    p_b, r_b, f_b, _ = precision_recall_fscore_support(pred_df["gold_label"], pred_df["pred_B_lr"], labels=LABELS)

    rows = [
        {
            "metric": "Accuracy",
            "variant_A_MNB": f"{corr_a}/{n_test} ({acc_a*100:.2f}%)",
            "variant_B_LR": f"{corr_b}/{n_test} ({acc_b*100:.2f}%)",
            "diff_B_minus_A": f"{(acc_b - acc_a)*100:+.2f} п.п.",
        },
        {
            "metric": "Macro-F1",
            "variant_A_MNB": f"{f1_a:.4f}",
            "variant_B_LR": f"{f1_b:.4f}",
            "diff_B_minus_A": f"{(f1_b - f1_a):+.4f}",
        },
    ]
    for i, lbl in enumerate(LABELS):
        rows.append({
            "metric": f"F1 ({LABEL_RU[lbl]})",
            "variant_A_MNB": f"{f_a[i]:.4f} (P={p_a[i]:.3f}, R={r_a[i]:.3f})",
            "variant_B_LR": f"{f_b[i]:.4f} (P={p_b[i]:.3f}, R={r_b[i]:.3f})",
            "diff_B_minus_A": f"{(f_b[i] - f_a[i]):+.4f}",
        })
    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(os.path.join(RESULTS_DIR, "summary.csv"), index=False, encoding="utf-8")

    # График 1: F1 по классам + общая точность
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=200)
    categories = [LABEL_RU[l] for l in LABELS] + ["Итого (Accuracy)"]
    vals_a = [f_a[i] * 100 for i in range(len(LABELS))] + [acc_a * 100]
    vals_b = [f_b[i] * 100 for i in range(len(LABELS))] + [acc_b * 100]

    x = np.arange(len(categories))
    width = 0.35
    rects1 = ax.bar(x - width/2, vals_a, width, label="Вариант А: MultinomialNB", color="#4C72B0", edgecolor="#2B4263", linewidth=0.7)
    rects2 = ax.bar(x + width/2, vals_b, width, label="Вариант Б: LogisticRegression", color="#DD8452", edgecolor="#7D492B", linewidth=0.7)

    ax.set_ylabel("Значение метрики, %", fontsize=10)
    ax.set_title("Сравнение F1 по категориям и общей точности (n = 120)", fontsize=11, pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9.5)
    ax.set_ylim(85, 102)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=True, fontsize=9)

    for rect in rects1:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    for rect in rects2:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "class_f1_comparison.png"), dpi=200)
    plt.close(fig)

    # График 2: Матрицы ошибок
    cm_a = confusion_matrix(pred_df["gold_label"], pred_df["pred_A_mnb"], labels=LABELS)
    cm_b = confusion_matrix(pred_df["gold_label"], pred_df["pred_B_lr"], labels=LABELS)
    ru_names = [LABEL_RU[l] for l in LABELS]

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), dpi=200)
    for ax, cm, title in [
        (axes[0], cm_a, "Вариант А: MultinomialNB (113/120)"),
        (axes[1], cm_b, "Вариант Б: LogisticRegression (114/120)"),
    ]:
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=30)
        ax.set_title(title, fontsize=10, pad=8)
        ax.set_xticks(range(len(LABELS)))
        ax.set_yticks(range(len(LABELS)))
        ax.set_xticklabels(ru_names, rotation=25, ha="right", fontsize=8.5)
        ax.set_yticklabels(ru_names, fontsize=8.5)
        ax.set_xlabel("Предсказанный класс", fontsize=9)
        ax.set_ylabel("Эталонный класс", fontsize=9)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = cm[i, j]
                color = "white" if val > 15 else "black"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=9.5, fontweight="bold" if val > 0 else "normal")

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "confusion_matrices.png"), dpi=200)
    plt.close(fig)

    print(f"Python {sys.version.split()[0]}, scikit-learn {sklearn.__version__}, pandas {pd.__version__}")
    print(f"Train: {len(train_df)}, Test: {len(test_df)}, Vocab: {len(vectorizer.vocabulary_)}")
    print(summary_df.to_string(index=False))

if __name__ == "__main__":
    main()
