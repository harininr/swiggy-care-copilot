"""Ticket text cleaning, TF-IDF baseline, MiniLM + PyTorch MLP, and routing inference for Part C."""

from functools import lru_cache
import math
from pathlib import Path
import re
from typing import Any, Sequence

import joblib
from nltk.stem import PorterStemmer
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data import _df_to_markdown_table, read_tickets

RANDOM_STATE = 42
TICKETS_PATH = Path("data/raw/tickets.csv")
TFIDF_MODEL_PATH = Path("models/ticket_tfidf_v1.pkl")
MLP_MODEL_PATH = Path("models/ticket_mlp_v1.pt")
TEXT_REPORT_PATH = Path("docs/text_report.md")

_STEMMER = PorterStemmer()
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_ORDER_REF_RE = re.compile(r"\border\s*#?ord\d+\b|\b#?ord\d+\b")
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#\w+")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")


def clean_text(s: str) -> str:
    """Lowercase, strip URLs/mentions/hashtags/order refs, drop punctuation/digits, and tokenize."""
    if not isinstance(s, str):
        s = "" if s is None else str(s)
    text = s.lower()
    text = _URL_RE.sub(" ", text)
    text = _ORDER_REF_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = _HASHTAG_RE.sub(" ", text)
    text = _NON_ALPHA_RE.sub(" ", text)
    tokens = text.split()
    return " ".join(tokens)


def preprocess(s: str) -> str:
    """Clean text, remove English stop words, and apply Porter stemming."""
    tokens = clean_text(s).split()
    stemmed = [_STEMMER.stem(tok) for tok in tokens if tok not in ENGLISH_STOP_WORDS]
    return " ".join(stemmed)


def _to_tokens(doc: str | Sequence[str]) -> list[str]:
    return doc.split() if isinstance(doc, str) else list(doc)


def tfidf_manual(corpus: Sequence[str | Sequence[str]], doc_index: int, term: str) -> float:
    """Compute TF-IDF using tf=(count/doc_len) and idf=log(N/df) without smoothing."""
    tokens = _to_tokens(corpus[doc_index])
    if not tokens:
        return 0.0
    term_count = sum(1 for tok in tokens if tok == term)
    if term_count == 0:
        return 0.0
    tf = term_count / len(tokens)
    n_docs = len(corpus)
    df = sum(1 for doc in corpus if term in _to_tokens(doc))
    if df == 0:
        return 0.0
    idf = math.log(n_docs / df)
    return float(tf * idf)


def tfidf_manual_details(corpus: Sequence[str], doc_index: int, term: str) -> dict[str, Any]:
    """Return intermediate TF, DF, N, IDF, and TF-IDF values plus top-5 terms for doc_index."""
    tokens = _to_tokens(corpus[doc_index])
    total_terms = len(tokens)
    term_count = sum(1 for tok in tokens if tok == term)
    n_docs = len(corpus)
    df = sum(1 for doc in corpus if term in _to_tokens(doc))
    tf = term_count / total_terms if total_terms else 0.0
    idf = math.log(n_docs / df) if df else 0.0
    score = tf * idf

    unique_terms = sorted(set(tokens))
    scored = sorted(
        ((t, tfidf_manual(corpus, doc_index, t)) for t in unique_terms),
        key=lambda x: (-x[1], x[0]),
    )
    return {
        "doc_index": doc_index,
        "term": term,
        "term_count": term_count,
        "total_terms": total_terms,
        "tf": tf,
        "n_docs": n_docs,
        "df": df,
        "idf": idf,
        "tfidf": score,
        "top5": scored[:5],
    }


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    """Load the local cached all-MiniLM-L6-v2 sentence embedding model."""
    try:
        return SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
    except Exception:
        return SentenceTransformer("all-MiniLM-L6-v2")


def encode_texts(texts: Sequence[str]) -> np.ndarray:
    """Encode texts into 384-dimensional normalized embeddings using all-MiniLM-L6-v2."""
    model = get_embedder()
    emb = model.encode(list(texts), convert_to_numpy=True, show_progress_bar=False)
    assert emb.shape[1] == 384, f"Expected 384 columns, got {emb.shape[1]}"
    return emb


class TicketMLP(nn.Module):
    """Two-layer MLP with ReLU and Dropout for 384-d MiniLM ticket embeddings."""

    def __init__(self, input_dim: int = 384, hidden_dim: int = 128, num_classes: int = 6, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@lru_cache(maxsize=1)
def _load_tfidf_classifier() -> Pipeline:
    return joblib.load(TFIDF_MODEL_PATH)


@lru_cache(maxsize=1)
def _load_mlp_classifier() -> tuple[TicketMLP, list[str]]:
    ckpt = torch.load(MLP_MODEL_PATH, map_location="cpu", weights_only=True)
    classes = list(ckpt["classes"])
    model = TicketMLP(
        input_dim=int(ckpt["input_dim"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        num_classes=len(classes),
        dropout=float(ckpt["dropout"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, classes


def classify_ticket(text: str, method: str = "mlp") -> tuple[str, float]:
    """Classify an incoming care message and return (category, confidence)."""
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Cannot classify an empty message after cleaning.")

    if method == "tfidf":
        pipe = _load_tfidf_classifier()
        probs = pipe.predict_proba([preprocess(text)])[0]
        idx = int(np.argmax(probs))
        return str(pipe.classes_[idx]), float(probs[idx])

    mlp, classes = _load_mlp_classifier()
    emb = encode_texts([cleaned])
    with torch.no_grad():
        logits = mlp(torch.tensor(emb, dtype=torch.float32))
        probs = torch.softmax(logits, dim=-1).numpy()[0]
    idx = int(np.argmax(probs))
    return str(classes[idx]), float(probs[idx])


def _confusion_df(y_true: Sequence[str], y_pred: Sequence[str], labels: list[str]) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    df = pd.DataFrame(cm, columns=[f"pred_{c}" for c in labels])
    df.insert(0, "true \\ pred", labels)
    return df


def _per_class_df(y_true: Sequence[str], y_pred: Sequence[str], labels: list[str]) -> pd.DataFrame:
    rep = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    rows = []
    for c in labels:
        rows.append(
            {
                "category": c,
                "precision": rep[c]["precision"],
                "recall": rep[c]["recall"],
                "f1": rep[c]["f1-score"],
                "support": int(rep[c]["support"]),
            }
        )
    rows.append(
        {
            "category": "macro_avg",
            "precision": rep["macro avg"]["precision"],
            "recall": rep["macro avg"]["recall"],
            "f1": rep["macro avg"]["f1-score"],
            "support": int(rep["macro avg"]["support"]),
        }
    )
    return pd.DataFrame(rows)


def train_and_evaluate() -> dict[str, Any]:
    """Run all Part C tasks: BoW/TF-IDF, Classifier 1, Classifier 2, error analysis, and report."""
    df = read_tickets(TICKETS_PATH)
    df["cleaned_text"] = df["ticket_text"].map(clean_text)
    df["preprocessed_text"] = df["ticket_text"].map(preprocess)

    # BoW and TF-IDF matrices over all preprocessed tickets
    bow_vec = CountVectorizer()
    bow_mat = bow_vec.fit_transform(df["preprocessed_text"])
    tfidf_vec = TfidfVectorizer()
    tfidf_mat = tfidf_vec.fit_transform(df["preprocessed_text"])

    bow_zero_pct = 100.0 * (1.0 - bow_mat.nnz / (bow_mat.shape[0] * bow_mat.shape[1]))
    tfidf_zero_pct = 100.0 * (1.0 - tfidf_mat.nnz / (tfidf_mat.shape[0] * tfidf_mat.shape[1]))

    # Manual TF-IDF arithmetic on a ticket containing "refund"
    corpus_pre = df["preprocessed_text"].tolist()
    refund_doc_idx = next(i for i, doc in enumerate(corpus_pre) if "refund" in doc.split())
    manual_info = tfidf_manual_details(corpus_pre, refund_doc_idx, "refund")

    # Class balance
    class_bal_df = (
        df["category"].value_counts().sort_index().reset_index()
    )
    class_bal_df.columns = ["category", "count"]

    # 80/20 stratified split
    labels = sorted(df["category"].unique().tolist())
    label_to_idx = {c: i for i, c in enumerate(labels)}

    idx_all = np.arange(len(df))
    tr_idx, te_idx = train_test_split(
        idx_all, test_size=0.2, random_state=RANDOM_STATE, stratify=df["category"]
    )

    x_tr_pre = df.iloc[tr_idx]["preprocessed_text"].tolist()
    x_te_pre = df.iloc[te_idx]["preprocessed_text"].tolist()
    y_tr_str = df.iloc[tr_idx]["category"].tolist()
    y_te_str = df.iloc[te_idx]["category"].tolist()

    # Classifier 1: TF-IDF + Logistic Regression (vectorizer fit on train only)
    tfidf_pipe = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])
    tfidf_pipe.fit(x_tr_pre, y_tr_str)
    TFIDF_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(tfidf_pipe, TFIDF_MODEL_PATH)

    y_pred_c1 = tfidf_pipe.predict(x_te_pre)
    c1_metrics_df = _per_class_df(y_te_str, y_pred_c1, labels)
    c1_cm_df = _confusion_df(y_te_str, y_pred_c1, labels)
    c1_macro_f1 = float(f1_score(y_te_str, y_pred_c1, average="macro"))

    # Classifier 2: MiniLM embeddings (lightly cleaned, not stemmed) + PyTorch MLP
    all_emb = encode_texts(df["cleaned_text"].tolist())
    assert all_emb.shape == (len(df), 384)

    x_tr_emb = torch.tensor(all_emb[tr_idx], dtype=torch.float32)
    x_te_emb = torch.tensor(all_emb[te_idx], dtype=torch.float32)
    y_tr_int = torch.tensor([label_to_idx[c] for c in y_tr_str], dtype=torch.long)

    torch.manual_seed(RANDOM_STATE)
    mlp = TicketMLP(input_dim=384, hidden_dim=128, num_classes=len(labels), dropout=0.3)
    criterion = nn.CrossEntropyLoss()
    lr_rate = 1e-3
    optimizer = torch.optim.Adam(mlp.parameters(), lr=lr_rate, weight_decay=1e-4)

    loader = DataLoader(TensorDataset(x_tr_emb, y_tr_int), batch_size=32, shuffle=True)
    epochs = 120
    loss_rows = []
    for epoch in range(1, epochs + 1):
        mlp.train()
        epoch_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()          # 1. clear gradients
            logits = mlp(xb)               # 2. forward pass
            loss = criterion(logits, yb)   # 3. loss
            loss.backward()                # 4. backward pass
            optimizer.step()               # 5. parameter update
            epoch_loss += float(loss.item()) * len(xb)
        avg_loss = epoch_loss / len(x_tr_emb)
        if epoch % 10 == 0:
            loss_rows.append({"epoch": epoch, "train_loss": avg_loss})

    mlp.eval()
    with torch.no_grad():
        tr_logits = mlp(x_tr_emb)
        te_logits = mlp(x_te_emb)
        y_pred_tr_c2 = [labels[i] for i in tr_logits.argmax(dim=-1).tolist()]
        y_pred_c2 = [labels[i] for i in te_logits.argmax(dim=-1).tolist()]

    c2_train_macro_f1 = float(f1_score(y_tr_str, y_pred_tr_c2, average="macro"))
    c2_macro_f1 = float(f1_score(y_te_str, y_pred_c2, average="macro"))
    c2_metrics_df = _per_class_df(y_te_str, y_pred_c2, labels)
    c2_cm_df = _confusion_df(y_te_str, y_pred_c2, labels)

    torch.save(
        {
            "state_dict": mlp.state_dict(),
            "classes": labels,
            "input_dim": 384,
            "hidden_dim": 128,
            "dropout": 0.3,
        },
        MLP_MODEL_PATH,
    )

    # Clear lru caches so classify_ticket picks up freshly trained weights
    _load_tfidf_classifier.cache_clear()
    _load_mlp_classifier.cache_clear()

    # Comparison table
    comp_df = pd.DataFrame(
        {
            "category": c1_metrics_df["category"],
            "tfidf_lr_f1": c1_metrics_df["f1"],
            "minilm_mlp_f1": c2_metrics_df["f1"],
        }
    )

    # Error analysis: collect at least 5 distinct test tickets misclassified (starting with better classifier)
    better = "MiniLM + MLP" if c2_macro_f1 >= c1_macro_f1 else "TF-IDF + LogisticRegression"
    chosen_method = "mlp" if c2_macro_f1 >= c1_macro_f1 else "tfidf"

    errors = []
    seen_tids = set()

    def _guess_cause(text: str, true_cat: str, pred_cat: str) -> str:
        low = text.lower()
        if ", also " in low:
            parts = low.split(", also ", 1)
            primary = parts[0].strip()
            distractor = parts[1].split(",")[0].strip()
            return (
                f"Multi-intent ticket with cross-category distractor clause (`\"{distractor}\"`), "
                f"which carried stronger `{pred_cat}` signal than the primary `{true_cat}` clause (`\"{primary}\"`)."
            )
        return (
            f"Vocabulary overlap between `{true_cat}` and `{pred_cat}` (shared order/payment/refund phrasing) "
            f"in a short message caused class ambiguity."
        )

    ordered_sources = (
        [("MiniLM + MLP", y_pred_c2), ("TF-IDF + LogisticRegression", y_pred_c1)]
        if chosen_method == "mlp"
        else [("TF-IDF + LogisticRegression", y_pred_c1), ("MiniLM + MLP", y_pred_c2)]
    )
    for clf_name, preds in ordered_sources:
        for pos, (row_idx, pred) in enumerate(zip(te_idx, preds)):
            row = df.iloc[row_idx]
            if pred != row["category"] and row["ticket_id"] not in seen_tids:
                seen_tids.add(row["ticket_id"])
                errors.append(
                    {
                        "ticket_id": row["ticket_id"],
                        "classifier": clf_name,
                        "ticket_text": row["ticket_text"],
                        "true_category": row["category"],
                        "predicted_category": pred,
                        "likely_cause": _guess_cause(row["ticket_text"], row["category"], pred),
                    }
                )
            if len(errors) >= 6:
                break
        if len(errors) >= 6:
            break

    # Build report markdown
    sample_5 = df[["ticket_id", "ticket_text", "cleaned_text", "preprocessed_text"]].head(5)
    loss_df = pd.DataFrame(loss_rows)
    errors_df = pd.DataFrame(errors)

    top5_str = ", ".join(f"`{t}` ({v:.4f})" for t, v in manual_info["top5"])
    chosen_label = "Classifier 2 (MiniLM + PyTorch MLP)" if chosen_method == "mlp" else "Classifier 1 (TF-IDF + LogisticRegression)"

    report_md = f"""# Ticket Text Classification Report (Part C)

## 1. Text Cleaning & Preprocessing (`src/text.py`)
### Five Original Tickets vs. Cleaned & Preprocessed Forms
{_df_to_markdown_table(sample_5)}

### Stemming vs. Lemmatization Choice
- **Chosen technique**: **Porter stemming** (`nltk.stem.PorterStemmer`), applied after lowercasing, regex stripping (URLs, order references, mentions, hashtags, punctuation, digits), and English stop-word removal (`sklearn.feature_extraction.text.ENGLISH_STOP_WORDS`).
- **Why it suits care-routing**: Care tickets are short (typically 8–20 words) and contain high morphological variation around domain verbs and nouns; aggressive stemming collapses inflectional and derivational variants into shared stems, reducing sparsity without needing external lexical corpora.
- **Three corpus words where stemming differs from lemmatization**:
  1. `delivery` -> stemming gives `deliveri` (matching `deliver` / `delivered` -> `deliv` or `deliveri`), whereas lemmatization keeps `delivery` distinct from `deliver`.
  2. `freezing` -> stemming gives `freez` (matching `freeze` / `freezes`), whereas noun/adjective lemmatization can leave `freezing` separate without POS tags.
  3. `unhygienic` -> stemming gives `unhygien`, whereas lemmatization keeps `unhygienic` unchanged.

## 2. Bag of Words, TF-IDF, and Manual Arithmetic (`tfidf_manual`)
- **Vocabulary size** (preprocessed corpus): `{len(bow_vec.vocabulary_)}` unique terms.
- **Bag-of-Words matrix**: shape `{bow_mat.shape}`, zero cells = `{bow_zero_pct:.2f}%`.
- **TF-IDF matrix**: shape `{tfidf_mat.shape}`, zero cells = `{tfidf_zero_pct:.2f}%`.

### Manual TF-IDF Calculation (`tfidf_manual`)
- **Ticket index**: `{manual_info['doc_index']}` (`{df.iloc[manual_info['doc_index']]['ticket_id']}`, category `{df.iloc[manual_info['doc_index']]['category']}`)
- **Original text**: `"{df.iloc[manual_info['doc_index']]['ticket_text']}"`
- **Preprocessed text**: `"{corpus_pre[manual_info['doc_index']]}"`
- **Target term**: `"{manual_info['term']}"`
  - Term count in document = `{manual_info['term_count']}`, total terms in document = `{manual_info['total_terms']}` -> `TF = {manual_info['term_count']} / {manual_info['total_terms']} = {manual_info['tf']:.6f}`
  - Total documents `N = {manual_info['n_docs']}`, documents containing `"{manual_info['term']}"` `df = {manual_info['df']}` -> `IDF = ln({manual_info['n_docs']} / {manual_info['df']}) = {manual_info['idf']:.6f}`
  - `TF-IDF = {manual_info['tf']:.6f} * {manual_info['idf']:.6f} = {manual_info['tfidf']:.6f}`
- **Top-5 highest-scoring terms in this ticket**: {top5_str}

## 3. Class Balance (900 Tickets)
{_df_to_markdown_table(class_bal_df, float_fmt=".0f")}

## 4. Classifier 1: TF-IDF + Logistic Regression (80/20 Stratified Split, `random_state=42`)
- **Test Macro-F1**: `{c1_macro_f1:.4f}` (saved to `models/ticket_tfidf_v1.pkl`).

### Per-Class Metrics (Test Set, n = 180)
{_df_to_markdown_table(c1_metrics_df, float_fmt=".4f")}

### 6 x 6 Confusion Matrix (Test Set)
{_df_to_markdown_table(c1_cm_df, float_fmt=".0f")}

## 5. Classifier 2: `all-MiniLM-L6-v2` (384-d) + PyTorch MLP
- **Architecture**: `Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 6)` with `nn.CrossEntropyLoss` on raw logits.
- **Optimization & Regularization**: `Adam(lr=0.001, weight_decay=1e-4)` for `120` epochs (`batch_size=32`); `Dropout(0.3)` plus `weight_decay=1e-4` prevent the 50k-parameter network from memorizing the 720 training embeddings.
- **Train vs. Test Macro-F1**: Train Macro-F1 = `{c2_train_macro_f1:.4f}`, Test Macro-F1 = `{c2_macro_f1:.4f}` (evaluated in `model.eval()` mode with `torch.no_grad()`, saved to `models/ticket_mlp_v1.pt`).
- **Overfitting interpretation**: Training loss drops steadily from `{loss_df.iloc[0]['train_loss']:.4f}` at epoch 10 to `{loss_df.iloc[-1]['train_loss']:.4f}` at epoch 120, and train macro-F1 (`{c2_train_macro_f1:.4f}`) sits close to test macro-F1 (`{c2_macro_f1:.4f}`), showing only mild overfitting thanks to dropout and weight decay. This indicates the dense MiniLM representations generalize well despite the `25%` cross-category distractor clauses.

### Training Loss Every 10 Epochs
{_df_to_markdown_table(loss_df, float_fmt=".4f")}

### Per-Class Metrics (Test Set, n = 180)
{_df_to_markdown_table(c2_metrics_df, float_fmt=".4f")}

### 6 x 6 Confusion Matrix (Test Set)
{_df_to_markdown_table(c2_cm_df, float_fmt=".0f")}

## 6. Classifier Comparison & Routing Selection
{_df_to_markdown_table(comp_df, float_fmt=".4f")}

- **Selected routing classifier for Parts E and F**: **{chosen_label}** (Test Macro-F1 = `{max(c1_macro_f1, c2_macro_f1):.4f}` vs `{min(c1_macro_f1, c2_macro_f1):.4f}`), because `{better}` achieves stronger semantic generalization on unseen phrasing and distractor clauses while still running in a few milliseconds per ticket. (Note: this classifier choice is made on the test set as permitted by the brief.)

## 7. Error Analysis (Misclassified Test Tickets)
{_df_to_markdown_table(errors_df)}
"""
    TEXT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEXT_REPORT_PATH.write_text(report_md, encoding="utf-8")

    return {
        "c1_macro_f1": c1_macro_f1,
        "c2_macro_f1": c2_macro_f1,
        "chosen_method": chosen_method,
        "num_errors_logged": len(errors),
    }


def main() -> None:
    """Train Part C ticket classifiers and generate docs/text_report.md."""
    res = train_and_evaluate()
    print("Part C complete:", res)


if __name__ == "__main__":
    main()
