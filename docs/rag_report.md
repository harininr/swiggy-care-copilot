# Policy Retrieval & Grounded Answers Report (Part D)

## 1. Chunking Comparison (`src/rag.py`)
- **Section chunker (`P01`–`P12`)**: `12` chunks (one complete policy per chunk, preserving each policy ID).
- **Fixed-size chunker (`200` characters)**: `15` chunks.

### Three Fixed-Size Chunks Splitting Mid-Word or Mid-Sentence
- **`F01`** (chars 200–400): `' more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.\n\n## P02 - Refund Timelines\nApproved refunds go back to the original paym'`
- **`F02`** (chars 400–600): `'ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl'`
- **`F04`** (chars 800–1000): `', whichever the customer prefers.\n\n## P04 - Food Quality Complaints\nComplaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a ref'`

- **Effect on meaning**: Fixed-character cuts sever words like `"payment"` into `"paym"` / `"ent"` and `"refund"` into `"ref"` / `"und"`, destroying token identity for embeddings and keywords while blending the tail of one policy (`P01`) with the header of the next (`P02`), which dilutes topic coherence and can misattribute rules across adjacent policies.

## 2. Embeddings & Cosine Similarity Verification
- Embedded both chunk sets with `all-MiniLM-L6-v2` (asserted `384` columns).
- Verified manual `cosine_sim(a, b)` against `sklearn.metrics.pairwise.cosine_similarity` across 25 vector pairs: **largest absolute difference = `6.766e-08`** (well within `1e-6`).
- Persisted the section-chunk vector store to `data/processed/policy_store.json`.

## 3. Retrieval Evaluation (12 Labelled In-Scope Questions)
### Hit@1 and Hit@3 Summary
| method | hit_at_1 | hit_at_3 |
| --- | --- | --- |
| Section Chunker (MiniLM) | 10/12 (83.3%) | 11/12 (91.7%) |
| Fixed-Size 200-char (MiniLM) | 10/12 (83.3%) | 11/12 (91.7%) |
| Keyword Baseline (Section Chunks) | 5/12 (41.7%) | 8/12 (66.7%) |

### Per-Question Top-1 Results
| q_num | question | expected | section_top1 | section_score | fixed_top1 | fixed_overlaps | keyword_top1 | keyword_overlap_words |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 | 0.4460 | F04 | P03,P04 | P04 | 2 |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 | 0.5340 | F02 | P02 | P05 | 1 |
| 3 | They forgot to include my raita | P03 | P03 | 0.3080 | F03 | P02,P03 | P01 | 0 |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 | 0.2763 | F04 | P03,P04 | P04 | 1 |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 | 0.5190 | F05 | P04,P05 | P02 | 2 |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 | 0.5507 | F07 | P06,P07 | P01 | 1 |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 | 0.4088 | F08 | P07 | P07 | 3 |
| 8 | Can I use two coupons together? | P08 | P08 | 0.4246 | F09 | P07,P08 | P01 | 0 |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 | 0.4905 | F10 | P08,P09 | P09 | 2 |
| 10 | The app freezes whenever I open the cart | P10 | P10 | 0.5306 | F12 | P10,P11 | P10 | 1 |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 | 0.6623 | F07 | P06,P07 | P11 | 4 |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 | 0.3322 | F14 | P12 | P02 | 1 |

### Vocabulary Gap Analysis (Keyword Fails, Section Semantic Succeeds)
- **Q2** (`"How long until the money is back in my bank account after cancelling?"`): keyword fails because `"money"` / `"bank account"` / `"cancelling"` do not match `P02` wording (`"approved refunds"`, `"payment method"`, `"business days"`), whereas `"cancelling"` pulls `P07` or `"bank"` misses.
- **Q3** (`"They forgot to include my raita"`): zero keyword overlap with `P03` (`"forgot"` / `"raita"` vs `"missing or incorrect item"`).
- **Q5** (`"Amount debited from my UPI but the order did not go through"`): `"UPI"` matches `P02` (`UPI refunds`) more strongly than `P05` (`"money is deducted but the order is not confirmed"` — phrasing gap on `"go through"` vs `"confirmed"`).
- **Q6** (`"Can I pay by cash for a 3000 rupee order?"`): `"3000 rupee"` vs `"2000 INR"` and `"cash"` stop-word/phrase dilution fail to distinguish `P06` from generic `"order"`/`"cash"` mentions.
- **Q8** (`"Can I use two coupons together?"`): `"coupons"` vs `"promo code"` (`P08`) has zero shared non-stopword tokens.

### Semantic Retrieval Failures (`Section Chunker`)
- **Q1** (`"My food reached after an hour, do I get anything for the wait?"` -> got `P04`, expected `P01`): `"food"` + `"after an hour"` overlaps semantically with `P04` (`"food ... within 1 hour of delivery"`), whereas `P01` expresses lateness as `"30 minutes"` / `"60 minutes"` after `"promised ETA"`.
- **Q12** (`"Nobody solved my issue for three days, who do I talk to?"` -> got `P03`, expected `P12`): `"three days"` and conversational `"who do I talk to"` do not match `P12`'s `"unresolved for 48 hours ... escalated to a senior care executive"`.

## 4. Hallucination Check (`MIN_SCORE = 0.25`)
- **Evidence for `MIN_SCORE = 0.25`**: Across the 15 queries below, the highest out-of-scope similarity score is `0.1381` (`"Recommend a good laptop under 60000 rupees"`), while the lowest in-scope similarity score is `0.2763` (`"The biryani was stone cold and soggy when it arrived"`). Setting `MIN_SCORE = 0.25` sits cleanly in the `[0.1381, 0.2763]` gap with a `0.1119` margin above the highest out-of-scope query.
- **In-scope accuracy under `MIN_SCORE = 0.25`**: `10/12` return the correct policy ID, and `0/12` in-scope questions are wrongly refused (Q1 and Q12 pass the threshold but retrieve `P04` and `P03`, respectively, as analyzed above).
- **Out-of-scope refusal rate**: `3/3` out-of-scope questions return exactly `No policy found for this question.`.

| scope | expected | query | top1_chunk | top1_score | outcome | answer_preview |
| --- | --- | --- | --- | --- | --- | --- |
| In-Scope | P01 | My food reached after an hour, do I get anything for the wait? | P04 | 0.4460 | P04 | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of d... |
| In-Scope | P02 | How long until the money is back in my bank account after cancelling? | P02 | 0.5340 | P02 | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI r... |
| In-Scope | P03 | They forgot to include my raita | P03 | 0.3080 | P03 | A missing or incorrect item must be reported within 2 hours of delivery. Care will either ... |
| In-Scope | P04 | The biryani was stone cold and soggy when it arrived | P04 | 0.2763 | P04 | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of d... |
| In-Scope | P05 | Amount debited from my UPI but the order did not go through | P05 | 0.5190 | P05 | If money is deducted but the order is not confirmed, the amount is reversed automatically ... |
| In-Scope | P06 | Can I pay by cash for a 3000 rupee order? | P06 | 0.5507 | P06 | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must b... |
| In-Scope | P07 | I changed my mind right after placing the order, any charge? | P07 | 0.4088 | P07 | An order can be cancelled free of charge within 60 seconds of placing it. After the restau... |
| In-Scope | P08 | Can I use two coupons together? | P08 | 0.4246 | P08 | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are... |
| In-Scope | P09 | I got a new SIM and need to update my registered number | P09 | 0.4905 | P09 | The registered mobile number can be changed from the account settings after verifying a on... |
| In-Scope | P10 | The app freezes whenever I open the cart | P10 | 0.5306 | P10 | For crashes, freezing or blank screens, customers should update the app to the latest vers... |
| In-Scope | P11 | Do Gold members pay delivery fee on small orders? | P11 | 0.6623 | P11 | Gold members get free delivery on orders above 199 INR and priority handling of care ticke... |
| In-Scope | P12 | Nobody solved my issue for three days, who do I talk to? | P03 | 0.3322 | P03 | A missing or incorrect item must be reported within 2 hours of delivery. Care will either ... |
| Out-of-Scope | REFUSE | What is the capital of Australia? | P11 | 0.0207 | REFUSED | No policy found for this question. |
| Out-of-Scope | REFUSE | Recommend a good laptop under 60000 rupees | P10 | 0.1381 | REFUSED | No policy found for this question. |
| Out-of-Scope | REFUSE | How do I invest in mutual funds? | P02 | 0.0462 | REFUSED | No policy found for this question. |

## 5. RAG vs. Fine-Tuning
Retrieval (RAG) suits a care policy handbook because policy numbers change frequently without notice.
For example, the 30-minute and 60-minute delay thresholds in `P01`, the INR 2,000 Cash on Delivery cap in `P06`,
and refund window durations in `P02` can all be updated by editing `data/raw/policies.md` and re-embedding 12 chunks in under a second.
Fine-tuning model weights on policy text would bake stale thresholds into parameters and risk hallucinating old rules after updates.
With retrieval, every answer is grounded directly in the current retrieved text and cites the exact policy ID (`[P01]`–`[P12]`).
Conversely, **refund-risk prediction (Part B)** is better solved by a trained supervised model (XGBoost) than by retrieval.
Predicting refund probability requires learning nonlinear interactions across numeric features (`delay_min`, `restaurant_rating`, `tenure`, `weather`),
which cannot be looked up from static handbook prose because no written policy states a per-order probability formula.
