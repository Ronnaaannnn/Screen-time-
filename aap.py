# ============================================
# Tkinter UI for Screen Time Logistic Regression
# ============================================

import tkinter as tk
from tkinter import ttk, messagebox, font
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, roc_curve, roc_auc_score,
                             ConfusionMatrixDisplay)
import threading
import os

# Try to import SMOTE; fall back to manual implementation
try:
    from imblearn.over_sampling import SMOTE
    _SMOTE_NATIVE = True
except ImportError:
    _SMOTE_NATIVE = False

# ─── Colour Palette ───────────────────────────────────────────────────────────
BG        = "#0F0F1A"
PANEL     = "#333366"
ACCENT    = "#E94560"
ACCENT2   = "#0F3460"
TEXT      = "#E0E0F0"
SUBTEXT   = "#8888AA"
SUCCESS   = "#4CAF50"
WARNING   = "#FFC107"
CARD      = "#16213E"

# ─── Global model state ───────────────────────────────────────────────────────
model        = None
scaler       = None
feature_cols = None
trained      = False


# ══════════════════════════════════════════════════════════════════════════════
# Manual SMOTE (k-nearest neighbours synthetic oversampling)
# ══════════════════════════════════════════════════════════════════════════════
def _manual_smote(X, y, k=5, random_state=42):
    """Oversample the minority class using SMOTE logic (pure NumPy)."""
    rng = np.random.default_rng(random_state)
    X = np.array(X, dtype=float)
    y = np.array(y)

    classes, counts = np.unique(y, return_counts=True)
    majority_cls = classes[np.argmax(counts)]
    minority_cls = classes[np.argmin(counts)]

    X_min = X[y == minority_cls]
    n_majority = counts.max()
    n_minority = len(X_min)
    n_synthetic = n_majority - n_minority

    if n_synthetic <= 0:
        return X, y  # already balanced

    # For each minority sample find k nearest neighbours
    synthetic = []
    for i in range(n_synthetic):
        idx = rng.integers(0, n_minority)
        sample = X_min[idx]

        # Euclidean distances to all other minority samples
        dists = np.linalg.norm(X_min - sample, axis=1)
        dists[idx] = np.inf  # exclude self
        nn_indices = np.argsort(dists)[:k]
        nn = X_min[rng.choice(nn_indices)]

        gap = rng.random()
        synthetic.append(sample + gap * (nn - sample))

    synthetic = np.array(synthetic)
    X_resampled = np.vstack([X, synthetic])
    y_resampled = np.concatenate([y, np.full(n_synthetic, minority_cls)])
    return X_resampled, y_resampled


def apply_smote(X, y, random_state=42):
    """Apply SMOTE (native imblearn if available, else manual fallback)."""
    if _SMOTE_NATIVE:
        sm = SMOTE(random_state=random_state)
        return sm.fit_resample(X, y)
    return _manual_smote(X, y, random_state=random_state)


# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════
def styled_button(parent, text, cmd, bg=ACCENT, fg="white", pady=8):
    btn = tk.Button(parent, text=text, command=cmd,
                    bg=bg, fg=fg, relief="flat",
                    font=("Courier New", 10, "bold"),
                    padx=16, pady=pady, cursor="hand2",
                    activebackground="#c73652", activeforeground="white")
    btn.bind("<Enter>", lambda e: btn.config(bg="#c73652" if bg == ACCENT else "#1c4a80"))
    btn.bind("<Leave>", lambda e: btn.config(bg=bg))
    return btn


def section_label(parent, text):
    tk.Label(parent, text=text, bg=PANEL, fg=ACCENT,
             font=("Courier New", 12, "bold")).pack(anchor="w", pady=(12, 4))


def info_label(parent, text, small=False):
    tk.Label(parent, text=text, bg=PANEL, fg=SUBTEXT,
             font=("Courier New", 8 if small else 10)).pack(anchor="w")


# ══════════════════════════════════════════════════════════════════════════════
# Main Application
# ══════════════════════════════════════════════════════════════════════════════
class ScreenTimeApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Screen Time Analyser  │  Logistic Regression")
        self.geometry("1150x750")
        self.configure(bg=BG)
        self.resizable(True, True)

        self._build_header()
        self._build_body()
        self._build_status_bar()

    # ── Header ────────────────────────────────────────────────────────────────
    def _build_header(self):
        hdr = tk.Frame(self, bg=ACCENT2, height=60)
        hdr.pack(fill="x")
        tk.Label(hdr, text="◈  SCREEN TIME ANALYSER",
                 bg=ACCENT2, fg=TEXT,
                 font=("Courier New", 16, "bold")).pack(side="left", padx=24, pady=10)
        tk.Label(hdr, text="Indian Kids Screen Time  │  Logistic Regression",
                 bg=ACCENT2, fg=SUBTEXT,
                 font=("Courier New", 9)).pack(side="right", padx=24)

    # ── Body (sidebar + notebook) ─────────────────────────────────────────────
    def _build_body(self):
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True)

        self._build_sidebar(body)
        self._build_notebook(body)

    # ── Sidebar ───────────────────────────────────────────────────────────────
    def _build_sidebar(self, parent):
        sb = tk.Frame(parent, bg=PANEL, width=240)
        sb.pack(side="left", fill="y", padx=(8, 0), pady=8)
        sb.pack_propagate(False)

        tk.Label(sb, text="CONTROLS", bg=PANEL, fg=ACCENT,
                 font=("Courier New", 11, "bold")).pack(pady=(20, 8), padx=16, anchor="w")

        # CSV path
        tk.Label(sb, text="CSV File Path:", bg=PANEL, fg=TEXT,
                 font=("Courier New", 9)).pack(anchor="w", padx=16)
        self.csv_var = tk.StringVar(value="Indian_Kids_Screen_Time.csv")
        csv_entry = tk.Entry(sb, textvariable=self.csv_var, bg=CARD, fg=TEXT,
                             insertbackground=TEXT, relief="flat",
                             font=("Courier New", 9))
        csv_entry.pack(fill="x", padx=16, pady=(2, 12))

        # max_iter
        tk.Label(sb, text="max_iter:", bg=PANEL, fg=TEXT,
                 font=("Courier New", 9)).pack(anchor="w", padx=16)
        self.iter_var = tk.IntVar(value=1000)
        iter_spin = tk.Spinbox(sb, from_=100, to=5000, increment=100,
                               textvariable=self.iter_var,
                               bg=CARD, fg=TEXT, relief="flat",
                               font=("Courier New", 9), buttonbackground=ACCENT2)
        iter_spin.pack(fill="x", padx=16, pady=(2, 12))

        # test_size
        tk.Label(sb, text="Test Size (%):", bg=PANEL, fg=TEXT,
                 font=("Courier New", 9)).pack(anchor="w", padx=16)
        self.test_var = tk.IntVar(value=20)
        test_spin = tk.Spinbox(sb, from_=10, to=40, increment=5,
                               textvariable=self.test_var,
                               bg=CARD, fg=TEXT, relief="flat",
                               font=("Courier New", 9), buttonbackground=ACCENT2)
        test_spin.pack(fill="x", padx=16, pady=(2, 20))

        styled_button(sb, "▶  TRAIN MODEL", self._train_model).pack(fill="x", padx=16, pady=4)

        # divider
        tk.Frame(sb, bg=ACCENT2, height=1).pack(fill="x", padx=16, pady=16)

        # metrics display
        tk.Label(sb, text="METRICS", bg=PANEL, fg=ACCENT,
                 font=("Courier New", 11, "bold")).pack(anchor="w", padx=16)

        self.acc_var = tk.StringVar(value="—")
        self.cv_var  = tk.StringVar(value="—")
        self.auc_var = tk.StringVar(value="—")

        for label, var in [("Test Accuracy", self.acc_var),
                           ("CV Accuracy",   self.cv_var),
                           ("AUC Score",     self.auc_var)]:
            row = tk.Frame(sb, bg=PANEL)
            row.pack(fill="x", padx=16, pady=3)
            tk.Label(row, text=label + ":", bg=PANEL, fg=SUBTEXT,
                     font=("Courier New", 8)).pack(side="left")
            tk.Label(row, textvariable=var, bg=PANEL, fg=SUCCESS,
                     font=("Courier New", 10, "bold")).pack(side="right")

        # SMOTE toggle
        tk.Frame(sb, bg=ACCENT2, height=1).pack(fill="x", padx=16, pady=16)
        tk.Label(sb, text="SMOTE", bg=PANEL, fg=ACCENT,
                 font=("Courier New", 11, "bold")).pack(anchor="w", padx=16)
        self.smote_var = tk.BooleanVar(value=False)
        smote_cb = tk.Checkbutton(
            sb, text="Apply SMOTE oversampling",
            variable=self.smote_var,
            bg=PANEL, fg=TEXT, selectcolor=CARD,
            activebackground=PANEL, activeforeground=TEXT,
            font=("Courier New", 9), cursor="hand2")
        smote_cb.pack(anchor="w", padx=16, pady=(2, 4))
        tk.Label(sb, text="Balances minority class\nbefore training",
                 bg=PANEL, fg=SUBTEXT,
                 font=("Courier New", 7), justify="left").pack(anchor="w", padx=20)

    # ── Notebook (tabs) ───────────────────────────────────────────────────────
    def _build_notebook(self, parent):
        style = ttk.Style()
        style.theme_use("default")
        style.configure("TNotebook",        background=BG, borderwidth=0)
        style.configure("TNotebook.Tab",    background=PANEL, foreground=SUBTEXT,
                        font=("Courier New", 9, "bold"), padding=[12, 6])
        style.map("TNotebook.Tab",
                  background=[("selected", ACCENT2)],
                  foreground=[("selected", TEXT)])

        nb = ttk.Notebook(parent)
        nb.pack(side="left", fill="both", expand=True, padx=8, pady=8)

        self.tab_results = tk.Frame(nb, bg=PANEL)
        self.tab_charts  = tk.Frame(nb, bg=PANEL)
        self.tab_predict = tk.Frame(nb, bg=PANEL)

        nb.add(self.tab_results, text="  Results  ")
        nb.add(self.tab_charts,  text="  Charts   ")
        nb.add(self.tab_predict, text="  Predict  ")

        self._build_results_tab()
        self._build_charts_tab()
        self._build_predict_tab()

    # ── Tab: Results ──────────────────────────────────────────────────────────
    def _build_results_tab(self):
        f = self.tab_results
        tk.Label(f, text="Classification Report", bg=PANEL, fg=ACCENT,
                 font=("Courier New", 12, "bold")).pack(anchor="w", padx=20, pady=(16, 6))

        self.report_text = tk.Text(f, bg=CARD, fg=TEXT, relief="flat",
                                   font=("Courier New", 10),
                                   insertbackground=TEXT, height=16)
        self.report_text.pack(fill="both", expand=True, padx=20, pady=(0, 12))
        self.report_text.insert("end", "  Train the model to see results…")
        self.report_text.config(state="disabled")

    # ── Tab: Charts (sub-notebook) ────────────────────────────────────────────
    def _build_charts_tab(self):
        f = self.tab_charts

        inner_style = ttk.Style()
        inner_style.configure("Inner.TNotebook",     background=PANEL, borderwidth=0)
        inner_style.configure("Inner.TNotebook.Tab", background=CARD,  foreground=SUBTEXT,
                              font=("Courier New", 9), padding=[14, 5])
        inner_style.map("Inner.TNotebook.Tab",
                        background=[("selected", ACCENT)],
                        foreground=[("selected", "white")])

        inner_nb = ttk.Notebook(f, style="Inner.TNotebook")
        inner_nb.pack(fill="both", expand=True, padx=6, pady=6)

        self.tab_cm          = tk.Frame(inner_nb, bg=PANEL)
        self.tab_roc         = tk.Frame(inner_nb, bg=PANEL)
        self.tab_feat        = tk.Frame(inner_nb, bg=PANEL)
        self.tab_smote_before = tk.Frame(inner_nb, bg=PANEL)   # ← Before SMOTE
        self.tab_smote_after  = tk.Frame(inner_nb, bg=PANEL)   # ← After SMOTE

        inner_nb.add(self.tab_cm,           text="  Confusion Matrix  ")
        inner_nb.add(self.tab_roc,          text="  ROC Curve  ")
        inner_nb.add(self.tab_feat,         text="  Feature Importance  ")
        inner_nb.add(self.tab_smote_before, text="  Before SMOTE  ")
        inner_nb.add(self.tab_smote_after,  text="  After SMOTE  ")

        for tab in (self.tab_cm, self.tab_roc, self.tab_feat,
                    self.tab_smote_before, self.tab_smote_after):
            tk.Label(tab, text="\n  Train the model to see this chart…",
                     bg=PANEL, fg=SUBTEXT,
                     font=("Courier New", 11)).pack(pady=60)

    # ── Tab: Predict ──────────────────────────────────────────────────────────
    def _build_predict_tab(self):
        f = self.tab_predict

        canvas = tk.Canvas(f, bg=PANEL, highlightthickness=0)
        scrollbar = ttk.Scrollbar(f, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)

        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        self.predict_inner = tk.Frame(canvas, bg=PANEL)
        window_id = canvas.create_window((0, 0), window=self.predict_inner, anchor="nw")

        def on_configure(e):
            canvas.configure(scrollregion=canvas.bbox("all"))
            canvas.itemconfig(window_id, width=canvas.winfo_width())

        self.predict_inner.bind("<Configure>", on_configure)
        canvas.bind("<Configure>", on_configure)

        tk.Label(self.predict_inner,
                 text="Manual Prediction",
                 bg=PANEL, fg=ACCENT,
                 font=("Courier New", 13, "bold")).pack(anchor="w", padx=24, pady=(18, 4))

        tk.Label(self.predict_inner,
                 text="Fill in the fields below then click PREDICT",
                 bg=PANEL, fg=SUBTEXT,
                 font=("Courier New", 9)).pack(anchor="w", padx=24, pady=(0, 14))

        self.pred_fields = {}
        self._build_prediction_fields()

        styled_button(self.predict_inner, "⚡  PREDICT", self._do_predict).pack(
            padx=24, pady=16, anchor="w")

        result_card = tk.Frame(self.predict_inner, bg=CARD, padx=20, pady=14)
        result_card.pack(fill="x", padx=24, pady=(0, 10))

        tk.Label(result_card, text="Latest Prediction", bg=CARD, fg=SUBTEXT,
                 font=("Courier New", 9)).pack(anchor="w")
        self.pred_label = tk.Label(result_card, text="—", bg=CARD, fg=TEXT,
                                   font=("Courier New", 16, "bold"))
        self.pred_label.pack(anchor="w", pady=4)
        self.prob_label = tk.Label(result_card, text="", bg=CARD, fg=SUBTEXT,
                                   font=("Courier New", 9))
        self.prob_label.pack(anchor="w")

        hist_header = tk.Frame(self.predict_inner, bg=PANEL)
        hist_header.pack(fill="x", padx=24, pady=(10, 0))
        tk.Label(hist_header, text="Prediction History", bg=PANEL, fg=ACCENT,
                 font=("Courier New", 10, "bold")).pack(side="left")
        tk.Button(hist_header, text="Clear", command=self._clear_history,
                  bg=ACCENT2, fg=TEXT, relief="flat",
                  font=("Courier New", 8, "bold"), padx=8, pady=2,
                  cursor="hand2").pack(side="right")

        self.history_frame = tk.Frame(self.predict_inner, bg=PANEL)
        self.history_frame.pack(fill="x", padx=24, pady=(4, 20))
        self._pred_count = 0

    def _build_prediction_fields(self):
        tk.Label(self.predict_inner,
                 text="  ⚠  Train the model first to unlock prediction fields.",
                 bg=PANEL, fg=WARNING,
                 font=("Courier New", 9)).pack(anchor="w", padx=24, pady=10)

    def _rebuild_predict_fields(self):
        for w in self.predict_inner.winfo_children():
            w.destroy()

        self.pred_fields = {}

        tk.Label(self.predict_inner, text="Manual Prediction",
                 bg=PANEL, fg=ACCENT,
                 font=("Courier New", 13, "bold")).pack(anchor="w", padx=24, pady=(18, 4))
        tk.Label(self.predict_inner,
                 text="Fill in the fields below then click PREDICT",
                 bg=PANEL, fg=SUBTEXT,
                 font=("Courier New", 9)).pack(anchor="w", padx=24, pady=(0, 14))

        orig            = self._orig_data
        target_column   = "Exceeded_Recommended_Limit"
        feature_raw_cols = [c for c in orig.columns if c != target_column]

        yes_no_vals = {"Yes", "No", "TRUE", "FALSE", "True", "False"}
        bool_vals   = {True, False}
        gender_vals = {"Male", "Female"}

        numeric_cols  = []
        category_cols = []

        for col in feature_raw_cols:
            unique     = orig[col].dropna().unique()
            unique_str = set(str(v) for v in unique)
            if unique_str.issubset(yes_no_vals) or set(unique).issubset(bool_vals):
                category_cols.append((col, ["Yes", "No"]))
            elif unique_str.issubset(gender_vals):
                category_cols.append((col, ["Male", "Female"]))
            elif orig[col].dtype == object:
                opts = sorted([str(v) for v in unique])
                category_cols.append((col, opts))
            else:
                numeric_cols.append(col)

        if numeric_cols:
            tk.Label(self.predict_inner, text="── Numeric Fields ──",
                     bg=PANEL, fg=ACCENT2,
                     font=("Courier New", 9, "bold")).pack(anchor="w", padx=24, pady=(4, 2))

        for col in numeric_cols:
            median_val = orig[col].median()
            row = tk.Frame(self.predict_inner, bg=PANEL)
            row.pack(fill="x", padx=24, pady=3)
            tk.Label(row, text=f"{col}:", bg=PANEL, fg=TEXT,
                     font=("Courier New", 9), width=30, anchor="w").pack(side="left")
            var = tk.StringVar(value=str(round(float(median_val), 2)))
            tk.Entry(row, textvariable=var, bg=CARD, fg=TEXT,
                     insertbackground=TEXT, relief="flat",
                     font=("Courier New", 10), width=12).pack(side="left", padx=6)
            tk.Label(row, text=f"(median: {median_val:.2f})",
                     bg=PANEL, fg=SUBTEXT,
                     font=("Courier New", 8)).pack(side="left", padx=4)
            self.pred_fields[col] = ("numeric", var)

        if category_cols:
            tk.Label(self.predict_inner, text="── Categorical Fields ──",
                     bg=PANEL, fg=ACCENT2,
                     font=("Courier New", 9, "bold")).pack(anchor="w", padx=24, pady=(14, 2))

        for col, opts in category_cols:
            row = tk.Frame(self.predict_inner, bg=PANEL)
            row.pack(fill="x", padx=24, pady=3)
            tk.Label(row, text=f"{col}:", bg=PANEL, fg=TEXT,
                     font=("Courier New", 9), width=30, anchor="w").pack(side="left")
            var = tk.StringVar(value=opts[0])
            ttk.Combobox(row, textvariable=var, values=opts,
                         state="readonly", width=12,
                         font=("Courier New", 9)).pack(side="left", padx=6)
            self.pred_fields[col] = ("categorical", var)

        styled_button(self.predict_inner, "⚡  PREDICT", self._do_predict).pack(
            padx=24, pady=16, anchor="w")

        result_card = tk.Frame(self.predict_inner, bg=CARD, padx=20, pady=14)
        result_card.pack(fill="x", padx=24, pady=(0, 10))
        tk.Label(result_card, text="Latest Prediction", bg=CARD, fg=SUBTEXT,
                 font=("Courier New", 9)).pack(anchor="w")
        self.pred_label = tk.Label(result_card, text="—", bg=CARD, fg=TEXT,
                                   font=("Courier New", 16, "bold"))
        self.pred_label.pack(anchor="w", pady=4)
        self.prob_label = tk.Label(result_card, text="", bg=CARD, fg=SUBTEXT,
                                   font=("Courier New", 9))
        self.prob_label.pack(anchor="w")

        hist_header = tk.Frame(self.predict_inner, bg=PANEL)
        hist_header.pack(fill="x", padx=24, pady=(10, 0))
        tk.Label(hist_header, text="Prediction History", bg=PANEL, fg=ACCENT,
                 font=("Courier New", 10, "bold")).pack(side="left")
        tk.Button(hist_header, text="Clear", command=self._clear_history,
                  bg=ACCENT2, fg=TEXT, relief="flat",
                  font=("Courier New", 8, "bold"), padx=8, pady=2,
                  cursor="hand2").pack(side="right")
        self.history_frame = tk.Frame(self.predict_inner, bg=PANEL)
        self.history_frame.pack(fill="x", padx=24, pady=(4, 20))
        self._pred_count = 0

    # ── Status bar ────────────────────────────────────────────────────────────
    def _build_status_bar(self):
        self.status_var = tk.StringVar(value="Ready.  Load a CSV and click Train.")
        bar = tk.Label(self, textvariable=self.status_var,
                       bg=ACCENT2, fg=SUBTEXT,
                       font=("Courier New", 8), anchor="w", padx=12)
        bar.pack(side="bottom", fill="x")

    # ══════════════════════════════════════════════════════════════════════════
    # Training Logic
    # ══════════════════════════════════════════════════════════════════════════
    def _train_model(self):
        self.status_var.set("Loading & training… please wait.")
        self.update_idletasks()
        thread = threading.Thread(target=self._run_training, daemon=True)
        thread.start()

    def _run_training(self):
        global model, scaler, feature_cols, trained
        try:
            csv_path = self.csv_var.get().strip()
            if not os.path.exists(csv_path):
                self.after(0, lambda: messagebox.showerror(
                    "File Not Found",
                    f"Cannot find:\n{csv_path}\n\nPlease check the path and try again."))
                self.after(0, lambda: self.status_var.set("Error: CSV not found."))
                return

            data = pd.read_csv(csv_path)

            df = data.copy()
            df.replace({"Yes": 1, "No": 0, "TRUE": 1, "FALSE": 0,
                        "True": 1, "False": 0, "Male": 1, "Female": 0}, inplace=True)
            df = pd.get_dummies(df, drop_first=True)

            target_column = "Exceeded_Recommended_Limit"
            if target_column not in df.columns:
                self.after(0, lambda: messagebox.showerror(
                    "Column Missing",
                    f"'{target_column}' column not found in the CSV."))
                return

            X = df.drop(target_column, axis=1)
            y = df[target_column]
            feature_cols = list(X.columns)

            sc = StandardScaler()
            X_scaled = sc.fit_transform(X)

            # ── Class counts BEFORE SMOTE ──────────────────────────────────────
            classes_before, counts_before = np.unique(y, return_counts=True)

            # ── Optionally apply SMOTE ─────────────────────────────────────────
            use_smote = self.smote_var.get()
            if use_smote:
                X_scaled_bal, y_bal = apply_smote(X_scaled, y.values)
                classes_after, counts_after = np.unique(y_bal, return_counts=True)
            else:
                X_scaled_bal, y_bal = X_scaled, y.values
                classes_after, counts_after = classes_before, counts_before

            ts = self.test_var.get() / 100
            X_train, X_test, y_train, y_test = train_test_split(
                X_scaled_bal, y_bal, test_size=ts, random_state=42)

            m = LogisticRegression(max_iter=self.iter_var.get())
            m.fit(X_train, y_train)

            y_pred = m.predict(X_test)
            y_prob = m.predict_proba(X_test)[:, 1]

            acc    = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred)
            cm     = confusion_matrix(y_test, y_pred)
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            auc    = roc_auc_score(y_test, y_prob)
            cv     = cross_val_score(m, X_scaled_bal, y_bal, cv=5)
            importance = m.coef_[0]

            model        = m
            scaler       = sc
            feature_cols = list(X.columns)
            trained      = True

            self._orig_data = data.copy()

            smote_info = {
                "used": use_smote,
                "classes_before": classes_before,
                "counts_before":  counts_before,
                "classes_after":  classes_after,
                "counts_after":   counts_after,
            }

            self.after(0, lambda: self._update_ui(
                acc, cv, auc, report, cm, fpr, tpr, importance, X.columns, smote_info))

        except Exception as ex:
            import traceback
            self.after(0, lambda: messagebox.showerror("Training Error",
                                                        str(ex) + "\n\n" + traceback.format_exc()))
            self.after(0, lambda: self.status_var.set("Training failed."))

    def _update_ui(self, acc, cv, auc, report, cm, fpr, tpr, importance, cols, smote_info):
        self.acc_var.set(f"{acc:.4f}")
        self.cv_var.set(f"{cv.mean():.4f}")
        self.auc_var.set(f"{auc:.4f}")

        self.report_text.config(state="normal")
        self.report_text.delete("1.0", "end")
        self.report_text.insert("end", report)
        self.report_text.config(state="disabled")

        self._draw_charts(cm, fpr, tpr, auc, importance, cols, smote_info)
        self._rebuild_predict_fields()

        smote_tag = "  │  SMOTE ON" if smote_info["used"] else "  │  SMOTE OFF"
        self.status_var.set(
            f"Training complete ✓  │  Accuracy: {acc:.4f}  │  "
            f"CV Mean: {cv.mean():.4f}  │  AUC: {auc:.4f}{smote_tag}")

    # ══════════════════════════════════════════════════════════════════════════
    # Charts
    # ══════════════════════════════════════════════════════════════════════════
    def _clear_tab(self, tab):
        for w in tab.winfo_children():
            w.destroy()

    def _embed_fig(self, fig, tab):
        canvas = FigureCanvasTkAgg(fig, master=tab)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)

    def _draw_charts(self, cm, fpr, tpr, auc, importance, cols, smote_info):
        self._draw_confusion_matrix(cm)
        self._draw_roc_curve(fpr, tpr, auc)
        self._draw_feature_importance(importance, cols)
        self._draw_smote_before(smote_info)
        self._draw_smote_after(smote_info)

    # ── Confusion Matrix ──────────────────────────────────────────────────────
    def _draw_confusion_matrix(self, cm):
        self._clear_tab(self.tab_cm)

        tk.Label(self.tab_cm, text="Confusion Matrix", bg=PANEL, fg=ACCENT,
                 font=("Courier New", 13, "bold")).pack(anchor="w", padx=20, pady=(14, 2))
        tk.Label(self.tab_cm,
                 text="Rows = Actual class  │  Columns = Predicted class",
                 bg=PANEL, fg=SUBTEXT, font=("Courier New", 8)).pack(anchor="w", padx=20, pady=(0, 8))

        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        fig.patch.set_facecolor(PANEL)
        ax.set_facecolor(CARD)

        im = ax.imshow(cm, cmap="Blues")
        fig.colorbar(im, ax=ax)

        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["No (0)", "Yes (1)"], color=TEXT, fontsize=11)
        ax.set_yticklabels(["No (0)", "Yes (1)"], color=TEXT, fontsize=11)
        ax.set_xlabel("Predicted Label", color=SUBTEXT, fontsize=11)
        ax.set_ylabel("Actual Label",    color=SUBTEXT, fontsize=11)
        ax.set_title("Confusion Matrix", color=ACCENT, fontsize=13, weight="bold", pad=14)

        labels = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{labels[i][j]}\n{cm[i, j]}",
                        ha="center", va="center",
                        color=TEXT, fontsize=14, weight="bold")

        for spine in ax.spines.values():
            spine.set_edgecolor(ACCENT2)
        ax.tick_params(colors=SUBTEXT)
        fig.tight_layout(pad=2)
        self._embed_fig(fig, self.tab_cm)

    # ── ROC Curve ─────────────────────────────────────────────────────────────
    def _draw_roc_curve(self, fpr, tpr, auc):
        self._clear_tab(self.tab_roc)

        tk.Label(self.tab_roc, text="ROC Curve", bg=PANEL, fg=ACCENT,
                 font=("Courier New", 13, "bold")).pack(anchor="w", padx=20, pady=(14, 2))
        tk.Label(self.tab_roc,
                 text="Area Under the Curve (AUC) — closer to 1.0 is better",
                 bg=PANEL, fg=SUBTEXT, font=("Courier New", 8)).pack(anchor="w", padx=20, pady=(0, 8))

        fig, ax = plt.subplots(figsize=(6.5, 5))
        fig.patch.set_facecolor(PANEL)
        ax.set_facecolor(CARD)

        ax.fill_between(fpr, tpr, alpha=0.15, color=ACCENT)
        ax.plot(fpr, tpr, color=ACCENT, lw=2.5, label=f"Model  (AUC = {auc:.4f})")
        ax.plot([0, 1], [0, 1], color=SUBTEXT, lw=1.2, linestyle="--", label="Random classifier")

        ax.set_xlabel("False Positive Rate", color=SUBTEXT, fontsize=11)
        ax.set_ylabel("True Positive Rate",  color=SUBTEXT, fontsize=11)
        ax.set_title("ROC Curve", color=ACCENT, fontsize=13, weight="bold", pad=14)
        ax.legend(facecolor=CARD, edgecolor=ACCENT2, labelcolor=TEXT, fontsize=9)
        ax.tick_params(colors=SUBTEXT)
        for spine in ax.spines.values():
            spine.set_edgecolor(ACCENT2)

        ax.annotate(f"AUC = {auc:.4f}",
                    xy=(0.6, 0.35), color=ACCENT,
                    fontsize=13, weight="bold",
                    bbox=dict(boxstyle="round,pad=0.4", fc=CARD, ec=ACCENT, lw=1.2))

        fig.tight_layout(pad=2)
        self._embed_fig(fig, self.tab_roc)

    # ── Feature Importance ────────────────────────────────────────────────────
    def _draw_feature_importance(self, importance, cols):
        self._clear_tab(self.tab_feat)

        tk.Label(self.tab_feat, text="Feature Importance", bg=PANEL, fg=ACCENT,
                 font=("Courier New", 13, "bold")).pack(anchor="w", padx=20, pady=(14, 2))
        tk.Label(self.tab_feat,
                 text="Logistic Regression coefficients  │  Red = positive influence,  Blue = negative",
                 bg=PANEL, fg=SUBTEXT, font=("Courier New", 8)).pack(anchor="w", padx=20, pady=(0, 8))

        sorted_idx  = np.argsort(importance)
        imp_sorted  = importance[sorted_idx]
        cols_sorted = np.array(cols)[sorted_idx]
        bar_colors  = [ACCENT if v >= 0 else ACCENT2 for v in imp_sorted]

        fig_h = max(5, len(cols) * 0.38)
        fig, ax = plt.subplots(figsize=(7, fig_h))
        fig.patch.set_facecolor(PANEL)
        ax.set_facecolor(CARD)

        bars = ax.barh(range(len(cols_sorted)), imp_sorted,
                       color=bar_colors, edgecolor="none", height=0.6)

        for bar, val in zip(bars, imp_sorted):
            xpos = bar.get_width() + (0.005 if val >= 0 else -0.005)
            ax.text(xpos, bar.get_y() + bar.get_height() / 2,
                    f"{val:+.3f}", va="center",
                    ha="left" if val >= 0 else "right",
                    color=TEXT, fontsize=7)

        ax.set_yticks(range(len(cols_sorted)))
        ax.set_yticklabels(cols_sorted, color=TEXT, fontsize=8)
        ax.set_xlabel("Coefficient Value", color=SUBTEXT, fontsize=10)
        ax.set_title("Feature Importance  (Logistic Regression Coefficients)",
                     color=ACCENT, fontsize=11, weight="bold", pad=12)
        ax.axvline(0, color=SUBTEXT, lw=0.8, linestyle="--")
        ax.tick_params(axis="x", colors=SUBTEXT)
        for spine in ax.spines.values():
            spine.set_edgecolor(ACCENT2)

        fig.tight_layout(pad=2)
        self._embed_fig(fig, self.tab_feat)

    # ── SMOTE helpers ─────────────────────────────────────────────────────────
    def _smote_single_chart(self, tab, title, subtitle, classes, counts,
                             used, badge_color, badge_text):
        """Render a full-page bar chart for one SMOTE phase into *tab*."""
        self._clear_tab(tab)

        # ── Header area ───────────────────────────────────────────────────────
        header = tk.Frame(tab, bg=PANEL)
        header.pack(fill="x", padx=20, pady=(14, 0))

        tk.Label(header, text=title, bg=PANEL, fg=ACCENT,
                 font=("Courier New", 13, "bold")).pack(side="left")

        # Status badge (pill)
        badge = tk.Label(header, text=badge_text, bg=badge_color, fg="white",
                         font=("Courier New", 8, "bold"), padx=10, pady=3,
                         relief="flat")
        badge.pack(side="right", padx=4)

        tk.Label(tab, text=subtitle, bg=PANEL, fg=SUBTEXT,
                 font=("Courier New", 8),
                 wraplength=680, justify="left").pack(anchor="w", padx=20, pady=(4, 8))

        # ── Build values ──────────────────────────────────────────────────────
        class_labels = ["No (0)", "Yes (1)"]
        vals = [0, 0]
        for cls, cnt in zip(classes, counts):
            vals[int(cls)] = cnt

        total   = sum(vals)
        palette = [ACCENT2, ACCENT]

        fig, ax = plt.subplots(figsize=(7, 4.8))
        fig.patch.set_facecolor(PANEL)
        ax.set_facecolor(CARD)

        bars = ax.bar(class_labels, vals, color=palette,
                      edgecolor="none", width=0.45)

        # Value + percentage labels
        for bar, val in zip(bars, vals):
            pct = val / total * 100 if total else 0
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + total * 0.012,
                    f"{val:,}\n({pct:.1f}%)",
                    ha="center", va="bottom",
                    color=TEXT, fontsize=12, weight="bold")

        # Imbalance ratio box
        if vals[0] > 0 and vals[1] > 0:
            ratio = max(vals) / min(vals)
            ax.annotate(
                f"Imbalance ratio  {ratio:.2f} : 1\nTotal samples: {total:,}",
                xy=(0.97, 0.97), xycoords="axes fraction",
                ha="right", va="top", color=SUBTEXT, fontsize=9,
                bbox=dict(boxstyle="round,pad=0.5", fc=CARD, ec=ACCENT2, lw=1.2))

        ax.set_ylabel("Number of Samples", color=SUBTEXT, fontsize=11)
        ax.set_xlabel("Class  (Exceeded Recommended Limit)", color=SUBTEXT, fontsize=10)
        ax.set_title(title, color=ACCENT, fontsize=13, weight="bold", pad=14)
        ax.set_ylim(0, max(vals) * 1.25)
        ax.tick_params(colors=SUBTEXT, labelsize=11)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
        for spine in ax.spines.values():
            spine.set_edgecolor(ACCENT2)

        # Horizontal reference line at balance point
        balance_line = total / 2
        ax.axhline(balance_line, color=SUCCESS, lw=1.2, linestyle="--", alpha=0.6)
        ax.text(1.02, balance_line, "Perfect balance",
                va="center", ha="left", color=SUCCESS, fontsize=8,
                transform=ax.get_yaxis_transform())

        fig.tight_layout(pad=2)
        self._embed_fig(fig, tab)

    # ── Before SMOTE page ─────────────────────────────────────────────────────
    def _draw_smote_before(self, smote_info):
        used      = smote_info["used"]
        classes_b = smote_info["classes_before"]
        counts_b  = smote_info["counts_before"]

        subtitle = ("Original class distribution from the CSV before any resampling. "
                    "An imbalanced dataset can bias the model toward the majority class.")

        self._smote_single_chart(
            tab         = self.tab_smote_before,
            title       = "Before SMOTE  —  Original Distribution",
            subtitle    = subtitle,
            classes     = classes_b,
            counts      = counts_b,
            used        = used,
            badge_color = ACCENT2,
            badge_text  = "ORIGINAL DATA",
        )

    # ── After SMOTE page ──────────────────────────────────────────────────────
    def _draw_smote_after(self, smote_info):
        used      = smote_info["used"]
        classes_a = smote_info["classes_after"]
        counts_a  = smote_info["counts_after"]

        if used:
            subtitle = ("After SMOTE oversampling: synthetic minority-class samples were "
                        "generated via k-NN interpolation until both classes are equal in size.")
            badge_color = SUCCESS
            badge_text  = "SMOTE APPLIED"
        else:
            subtitle = ("SMOTE was NOT applied this run — both pages show the same original "
                        "distribution.  Enable SMOTE in the sidebar and re-train to see the effect.")
            badge_color = WARNING
            badge_text  = "SMOTE OFF"

        self._smote_single_chart(
            tab         = self.tab_smote_after,
            title       = "After SMOTE  —  Resampled Distribution",
            subtitle    = subtitle,
            classes     = classes_a,
            counts      = counts_a,
            used        = used,
            badge_color = badge_color,
            badge_text  = badge_text,
        )

    # ══════════════════════════════════════════════════════════════════════════
    # Prediction
    # ══════════════════════════════════════════════════════════════════════════
    def _clear_history(self):
        for w in self.history_frame.winfo_children():
            w.destroy()
        self._pred_count = 0

    def _do_predict(self):
        global model, scaler, feature_cols, trained

        if not trained or model is None:
            messagebox.showwarning("Model Not Trained",
                                   "Please train the model first.")
            return

        try:
            raw_input = {}
            for col, (ftype, var) in self.pred_fields.items():
                raw_input[col] = var.get().strip()

            input_df = pd.DataFrame([raw_input])
            input_df.replace({"Yes": 1, "No": 0, "TRUE": 1, "FALSE": 0,
                               "True": 1, "False": 0, "Male": 1, "Female": 0},
                              inplace=True)

            for col in input_df.columns:
                try:
                    input_df[col] = input_df[col].astype(float)
                except (ValueError, TypeError):
                    pass

            input_df = pd.get_dummies(input_df, drop_first=True)

            for col in feature_cols:
                if col not in input_df.columns:
                    input_df[col] = 0
            input_df = input_df[feature_cols]

            X_scaled_input = scaler.transform(input_df)

            prediction  = model.predict(X_scaled_input)[0]
            probability = model.predict_proba(X_scaled_input)[0]

            if prediction == 1:
                result_text  = "⚠  Exceeded Recommended Limit"
                result_color = ACCENT
            else:
                result_text  = "✓  Within Recommended Limit"
                result_color = SUCCESS

            self.pred_label.config(text=result_text, fg=result_color)
            prob_text = (f"Confidence: {max(probability):.1%}   "
                         f"(P(Yes)={probability[1]:.1%}  |  P(No)={probability[0]:.1%})")
            self.prob_label.config(text=prob_text)

            self._pred_count += 1
            entry_bg  = CARD if self._pred_count % 2 == 0 else "#12192e"
            row_frame = tk.Frame(self.history_frame, bg=entry_bg, padx=10, pady=6)
            row_frame.pack(fill="x", pady=1)

            tk.Label(row_frame, text=f"#{self._pred_count:02d}",
                     bg=entry_bg, fg=SUBTEXT,
                     font=("Courier New", 8, "bold"), width=4).pack(side="left")
            tk.Label(row_frame, text=result_text,
                     bg=entry_bg, fg=result_color,
                     font=("Courier New", 9, "bold")).pack(side="left", padx=(6, 16))
            tk.Label(row_frame, text=prob_text,
                     bg=entry_bg, fg=SUBTEXT,
                     font=("Courier New", 8)).pack(side="left")

        except ValueError as ve:
            messagebox.showerror("Input Error",
                                 f"Invalid value: {ve}\n\nCheck all numeric fields.")
        except Exception as e:
            messagebox.showerror("Prediction Error", str(e))


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = ScreenTimeApp()
    app.mainloop()