# Ticket Text Classification Report (Part C)

## 1. Text Cleaning & Preprocessing (`src/text.py`)
### Five Original Tickets vs. Cleaned & Preprocessed Forms
| ticket_id | ticket_text | cleaned_text | preprocessed_text |
| --- | --- | --- | --- |
| T0545 | I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed | promis refund come account disappoint |
| T0161 | GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent | got paneer instead chicken wrong item deliv urgent |
| T0439 | CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT | card was charged and the app says payment pending this is urgent | card charg app say payment pend urgent |
| T0261 | incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent | incomplet order deliv raita absent |
| T0033 | order delayed by almost an hour, nobody is updating me, thanks | order delayed by almost an hour nobody is updating me thanks | order delay hour updat thank |

### Stemming vs. Lemmatization Choice
- **Chosen technique**: **Porter stemming** (`nltk.stem.PorterStemmer`), applied after lowercasing, regex stripping (URLs, order references, mentions, hashtags, punctuation, digits), and English stop-word removal (`sklearn.feature_extraction.text.ENGLISH_STOP_WORDS`).
- **Why it suits care-routing**: Care tickets are short (typically 8–20 words) and contain high morphological variation around domain verbs and nouns; aggressive stemming collapses inflectional and derivational variants into shared stems, reducing sparsity without needing external lexical corpora.
- **Three corpus words where stemming differs from lemmatization**:
  1. `delivery` -> stemming gives `deliveri` (matching `deliver` / `delivered` -> `deliv` or `deliveri`), whereas lemmatization keeps `delivery` distinct from `deliver`.
  2. `freezing` -> stemming gives `freez` (matching `freeze` / `freezes`), whereas noun/adjective lemmatization can leave `freezing` separate without POS tags.
  3. `unhygienic` -> stemming gives `unhygien`, whereas lemmatization keeps `unhygienic` unchanged.

## 2. Bag of Words, TF-IDF, and Manual Arithmetic (`tfidf_manual`)
- **Vocabulary size** (preprocessed corpus): `170` unique terms.
- **Bag-of-Words matrix**: shape `(900, 170)`, zero cells = `96.13%`.
- **TF-IDF matrix**: shape `(900, 170)`, zero cells = `96.13%`.

### Manual TF-IDF Calculation (`tfidf_manual`)
- **Ticket index**: `0` (`T0545`, category `refund_status`)
- **Original text**: `"I was promised a refund but nothing has come back to my account, very disappointed!!!"`
- **Preprocessed text**: `"promis refund come account disappoint"`
- **Target term**: `"refund"`
  - Term count in document = `1`, total terms in document = `5` -> `TF = 1 / 5 = 0.200000`
  - Total documents `N = 900`, documents containing `"refund"` `df = 129` -> `IDF = ln(900 / 129) = 1.942582`
  - `TF-IDF = 0.200000 * 1.942582 = 0.388516`
- **Top-5 highest-scoring terms in this ticket**: `come` (0.7167), `promis` (0.5627), `account` (0.5225), `disappoint` (0.5079), `refund` (0.3885)

## 3. Class Balance (900 Tickets)
| category | count |
| --- | --- |
| app_or_account | 150 |
| food_quality | 150 |
| late_delivery | 150 |
| payment_failure | 150 |
| refund_status | 150 |
| wrong_or_missing_item | 150 |

## 4. Classifier 1: TF-IDF + Logistic Regression (80/20 Stratified Split, `random_state=42`)
- **Test Macro-F1**: `0.9500` (saved to `models/ticket_tfidf_v1.pkl`).

### Per-Class Metrics (Test Set, n = 180)
| category | precision | recall | f1 | support |
| --- | --- | --- | --- | --- |
| app_or_account | 0.9032 | 0.9333 | 0.9180 | 30 |
| food_quality | 1.0000 | 0.9333 | 0.9655 | 30 |
| late_delivery | 0.9355 | 0.9667 | 0.9508 | 30 |
| payment_failure | 0.9375 | 1.0000 | 0.9677 | 30 |
| refund_status | 1.0000 | 0.9000 | 0.9474 | 30 |
| wrong_or_missing_item | 0.9355 | 0.9667 | 0.9508 | 30 |
| macro_avg | 0.9519 | 0.9500 | 0.9500 | 180 |

### 6 x 6 Confusion Matrix (Test Set)
| true \ pred | pred_app_or_account | pred_food_quality | pred_late_delivery | pred_payment_failure | pred_refund_status | pred_wrong_or_missing_item |
| --- | --- | --- | --- | --- | --- | --- |
| app_or_account | 28 | 0 | 1 | 1 | 0 | 0 |
| food_quality | 1 | 28 | 0 | 0 | 0 | 1 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 1 | 0 | 0 | 1 | 27 | 1 |
| wrong_or_missing_item | 0 | 0 | 1 | 0 | 0 | 29 |

## 5. Classifier 2: `all-MiniLM-L6-v2` (384-d) + PyTorch MLP
- **Architecture**: `Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 6)` with `nn.CrossEntropyLoss` on raw logits.
- **Optimization & Regularization**: `Adam(lr=0.001, weight_decay=1e-4)` for `120` epochs (`batch_size=32`); `Dropout(0.3)` plus `weight_decay=1e-4` prevent the 50k-parameter network from memorizing the 720 training embeddings.
- **Train vs. Test Macro-F1**: Train Macro-F1 = `1.0000`, Test Macro-F1 = `0.9779` (evaluated in `model.eval()` mode with `torch.no_grad()`, saved to `models/ticket_mlp_v1.pt`).
- **Overfitting interpretation**: Training loss drops steadily from `0.1585` at epoch 10 to `0.0107` at epoch 120, and train macro-F1 (`1.0000`) sits close to test macro-F1 (`0.9779`), showing only mild overfitting thanks to dropout and weight decay. This indicates the dense MiniLM representations generalize well despite the `25%` cross-category distractor clauses.

### Training Loss Every 10 Epochs
| epoch | train_loss |
| --- | --- |
| 10 | 0.1585 |
| 20 | 0.0733 |
| 30 | 0.0436 |
| 40 | 0.0284 |
| 50 | 0.0197 |
| 60 | 0.0172 |
| 70 | 0.0140 |
| 80 | 0.0110 |
| 90 | 0.0118 |
| 100 | 0.0105 |
| 110 | 0.0113 |
| 120 | 0.0107 |

### Per-Class Metrics (Test Set, n = 180)
| category | precision | recall | f1 | support |
| --- | --- | --- | --- | --- |
| app_or_account | 0.9355 | 0.9667 | 0.9508 | 30 |
| food_quality | 1.0000 | 0.9667 | 0.9831 | 30 |
| late_delivery | 1.0000 | 0.9667 | 0.9831 | 30 |
| payment_failure | 0.9677 | 1.0000 | 0.9836 | 30 |
| refund_status | 0.9667 | 0.9667 | 0.9667 | 30 |
| wrong_or_missing_item | 1.0000 | 1.0000 | 1.0000 | 30 |
| macro_avg | 0.9783 | 0.9778 | 0.9779 | 180 |

### 6 x 6 Confusion Matrix (Test Set)
| true \ pred | pred_app_or_account | pred_food_quality | pred_late_delivery | pred_payment_failure | pred_refund_status | pred_wrong_or_missing_item |
| --- | --- | --- | --- | --- | --- | --- |
| app_or_account | 29 | 0 | 0 | 1 | 0 | 0 |
| food_quality | 0 | 29 | 0 | 0 | 1 | 0 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 1 | 0 | 0 | 0 | 29 | 0 |
| wrong_or_missing_item | 0 | 0 | 0 | 0 | 0 | 30 |

## 6. Classifier Comparison & Routing Selection
| category | tfidf_lr_f1 | minilm_mlp_f1 |
| --- | --- | --- |
| app_or_account | 0.9180 | 0.9508 |
| food_quality | 0.9655 | 0.9831 |
| late_delivery | 0.9508 | 0.9831 |
| payment_failure | 0.9677 | 0.9836 |
| refund_status | 0.9474 | 0.9667 |
| wrong_or_missing_item | 0.9508 | 1.0000 |
| macro_avg | 0.9500 | 0.9779 |

- **Selected routing classifier for Parts E and F**: **Classifier 2 (MiniLM + PyTorch MLP)** (Test Macro-F1 = `0.9779` vs `0.9500`), because `MiniLM + MLP` achieves stronger semantic generalization on unseen phrasing and distractor clauses while still running in a few milliseconds per ticket. (Note: this classifier choice is made on the test set as permitted by the brief.)

## 7. Error Analysis (Misclassified Test Tickets)
| ticket_id | classifier | ticket_text | true_category | predicted_category | likely_cause |
| --- | --- | --- | --- | --- | --- |
| T0514 | MiniLM + MLP | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account | Multi-intent ticket with cross-category distractor clause (`"the app crashes every time i open the cart"`), which carried stronger `app_or_account` signal than the primary `refund_status` clause (`"cancelled my order last week and the money has not returned"`). |
| T0646 | MiniLM + MLP | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | refund_status | Multi-intent ticket with cross-category distractor clause (`"i was promised a refund but nothing has come back to my account"`), which carried stronger `refund_status` signal than the primary `food_quality` clause (`"the food was cold and tasted stale when it arrived"`). |
| T0091 | MiniLM + MLP | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank | late_delivery | app_or_account | Multi-intent ticket with cross-category distractor clause (`"the promo code field does not load and the screen goes blank"`), which carried stronger `app_or_account` signal than the primary `late_delivery` clause (`"the delivery partner is taking forever and the tracker is stuck"`). |
| T0756 | MiniLM + MLP | unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761 | app_or_account | payment_failure | Multi-intent ticket with cross-category distractor clause (`"the wallet payment did not go through yet money is gone order #ord001761"`), which carried stronger `payment_failure` signal than the primary `app_or_account` clause (`"unable to update my delivery address in the application"`). |
| T0596 | TF-IDF + LogisticRegression | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | refund_status | wrong_or_missing_item | Multi-intent ticket with cross-category distractor clause (`"they packed the wrong item and forgot the extra side"`), which carried stronger `wrong_or_missing_item` signal than the primary `refund_status` clause (`"cancelled my order last week and the money has not returned"`). |
| T0547 | TF-IDF + LogisticRegression | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks | refund_status | payment_failure | Multi-intent ticket with cross-category distractor clause (`"transaction declined error but balance reduced"`), which carried stronger `payment_failure` signal than the primary `refund_status` clause (`"refund shows processed but i have not received it in my bank"`). |
