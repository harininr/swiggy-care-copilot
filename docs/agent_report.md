# Care Agent Report (Part E)

## 1. Explicit Tool-Routing Rule Table (`src/agent.py`)
| condition | tools_called | context_source |
| --- | --- | --- |
| Empty or whitespace-only message | None | Validation refusal |
| Malformed order ID (not ORD + 6 digits) | None | Validation refusal |
| Key-facts recall query (name, city, last order) | None (reads Memory.key_facts) | [MEMORY] |
| Past-turn recall query (earlier/asked before) | None (Memory.recall(k=2)) | [MEMORY] |
| Valid order ID in message OR remembered order for lateness/compensation | get_order_details -> (stop if error) -> check_delay_compensation, predict_refund_risk | [P01] |
| Greeting / intro only | None (updates Memory.key_facts) | [MEMORY] |
| Policy / general support question (no order ID) | search_policy(message) | Top-3 [Pxx] or INSUFFICIENT_CONTEXT |

## 2. Invalid-Input Validation Behaviour
| case | input | tools_called | trace_actions | answer |
| --- | --- | --- | --- | --- |
| Empty / whitespace message | '   ' | [] | ['validation_refusal'] | Please enter a non-empty care question or order ID (for example, ORD000266) so I can assist you. |
| Malformed order ID | 'Where is ORD00026?' | [] | ['validation_refusal'] | The order ID 'ORD00026' is invalid. Please provide a valid order ID matching ORD followed by exactly six digits (for example, ORD000266). |
| Unknown well-formed order ID | 'ORD999999 never reached me' | ['get_order_details'] | ['get_order_details'] | I could not find order ORD999999 in our records. Please double-check your order ID and try again. |

## 3. Scripted 12-Turn Session Transcript (`MAX_CONTEXT_TOKENS = 150`)
| turn | user_text | answer | tools_called | buffer_tokens | older_turns_dropped | recalled_turns |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Hi, I am Aarav from Pune. | Hello Aarav from Pune! How can I help you with your Swiggy order or a care policy question today? [MEMORY] | None | 28 | 0 | None |
| 2 | My order ORD000266 was very late. | Order ORD000266 (promised 30 min, actual 134 min) had a delay of 104 minutes, so late-delivery compensation under policy P01 is INR 100 (refund risk probability: 0.751, high_risk=True). [P01] | get_order_details, check_delay_compensation, predict_refund_risk | 65 | 0 | Turn 1 (0.1524) |
| 3 | Will I get any compensation for it? | Order ORD000266 (promised 30 min, actual 134 min) had a delay of 104 minutes, so late-delivery compensation under policy P01 is INR 100 (refund risk probability: 0.751, high_risk=True). [P01] | get_order_details, check_delay_compensation, predict_refund_risk | 103 | 0 | Turn 2 (0.1132), Turn 1 (0.0451) |
| 4 | Also what is the refund timeline for UPI? | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | search_policy | 130 | 2 | Turn 2 (0.2707), Turn 3 (0.2178) |
| 5 | Can I use two promo codes next time? | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] | search_policy | 130 | 4 | Turn 2 (0.2399), Turn 3 (0.1533) |
| 6 | How do I change my registered mobile number? | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | search_policy | 136 | 6 | Turn 5 (0.2203), Turn 2 (0.1347) |
| 7 | Do Gold members get free delivery? | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | search_policy | 121 | 8 | Turn 2 (0.1921), Turn 3 (0.1879) |
| 8 | The app freezes on the cart page. | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | search_policy | 127 | 10 | Turn 2 (0.1882), Turn 7 (0.1296) |
| 9 | What is the cancellation fee after the restaurant accepts? | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] | search_policy | 137 | 12 | Turn 4 (0.3241), Turn 7 (0.3065) |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] | search_policy | 140 | 14 | Turn 7 (0.4200), Turn 9 (0.2303) |
| 11 | Remind me which order I complained about and what is my name? | Customer name: Aarav; city: Pune; last order you asked about: ORD000266. [MEMORY] | None | 123 | 16 | Turn 2 (0.4922), Turn 3 (0.1880) |
| 12 | What did I ask earlier about changing my number? | In turn 6 (cosine similarity 0.5552), you asked: "How do I change my registered mobile number?". [MEMORY] | None | 141 | 17 | Turn 6 (0.5552), Turn 11 (0.3059) |

### Memory Component Attribution (Turns 3, 11, and 12)
- **Turn 3 (`"Will I get any compensation for it?"`)**: Supplied by **`Memory.key_facts`** (`last_order_id = "ORD000266"`), triggering `get_order_details`, `check_delay_compensation`, and `predict_refund_risk` to report a `104`-minute delay and `INR 100` compensation under `[P01]`.
- **Turn 11 (`"Remind me which order I complained about and what is my name?"`)**: By Turn 11, older turns (`16` earlier entries, including Turns 1 and 2) have already been dropped from the 150-token buffer view; the answer (`Aarav`, `ORD000266`) is supplied by **`Memory.key_facts`** (`[MEMORY]`).
- **Turn 12 (`"What did I ask earlier about changing my number?"`)**: Supplied by **`Memory.vector_entries` (`recall`)**, retrieving **Turn 6** (`"How do I change my registered mobile number?"`; top recalled entries: `Turn 6 (0.5552), Turn 11 (0.3059)`) as the `[MEMORY]` context chunk.

## 4. Eight-Scenario Single-Message Evaluation
| scenario | message | tools_called | compensation | expected | answer | matches_expected |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation, predict_refund_risk | INR 100 (delay 104) | delay 104, INR 100, policy P01 | Order ORD000266 (promised 30 min, actual 134 min) had a delay of 104 minutes, so late-delivery compensation under policy P01 is INR 100 (refund risk probability: 0.751, high_risk=True). [P01] | Yes |
| 2 | Order ORD000047 arrived late | get_order_details, check_delay_compensation, predict_refund_risk | INR 50 (delay 58) | delay 58, INR 50, policy P01 | Order ORD000047 (promised 41 min, actual 99 min) had a delay of 58 minutes, so late-delivery compensation under policy P01 is INR 50 (refund risk probability: 0.440, high_risk=True). [P01] | Yes |
| 3 | ORD000009 reached after a long wait | get_order_details, check_delay_compensation, predict_refund_risk | INR 50 (delay 30) | delay 30, INR 50, policy P01 | Order ORD000009 (promised 37 min, actual 67 min) had a delay of 30 minutes, so late-delivery compensation under policy P01 is INR 50 (refund risk probability: 0.275, high_risk=True). [P01] | Yes |
| 4 | ORD000001 was a bit late | get_order_details, check_delay_compensation, predict_refund_risk | INR 0 (delay 29) | delay 29, INR 0 | Order ORD000001 (promised 31 min, actual 60 min) had a delay of 29 minutes, so late-delivery compensation under policy P01 is INR 0 (refund risk probability: 0.205, high_risk=True). [P01] | Yes |
| 5 | ORD000002 was fine, just checking the status | get_order_details, check_delay_compensation, predict_refund_risk | INR 0 (delay 8) | delay 8, INR 0 | Order ORD000002 (promised 29 min, actual 37 min) had a delay of 8 minutes, so late-delivery compensation under policy P01 is INR 0 (refund risk probability: 0.071, high_risk=False). [P01] | Yes |
| 6 | ORD999999 never reached me | get_order_details | N/A | only get_order_details called -> not found -> polite refusal | I could not find order ORD999999 in our records. Please double-check your order ID and try again. | Yes |
| 7 | Where is ORD00026? | None | N/A | malformed ID rejected, no tool called | The order ID 'ORD00026' is invalid. Please provide a valid order ID matching ORD followed by exactly six digits (for example, ORD000266). | Yes |
| 8 | How long does a card refund take? | search_policy | N/A | no order ID, search_policy used, policy P02 cited | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | Yes |

## 5. Single Agent vs. Multi-Agent Architecture
We built a single Perceive–Reason–Act–Observe agent because every request shares one user turn, one `Memory` instance, and four fast local Python tools that execute sequentially in milliseconds.
A single explicit rule table keeps validation, order lookup, risk scoring, policy search, and memory recall deterministic and straightforward to audit.
Running one agent also avoids inter-agent serialization overhead, duplicate prompt formatting, and state-synchronization bugs across short 12-turn sessions.
We would split this system into multiple specialized agents only if tool latencies, domain complexity, or team ownership grew substantially (for example, live database APIs, external refund webhooks, or multi-lingual escalations).
If split, we would define three agents: a **Triage & Guardrail Agent** (owns input validation, order-ID verification, and ticket classification),
an **Order & Risk Investigator Agent** (owns `get_order_details`, `check_delay_compensation`, and `predict_refund_risk`), and a **Policy & Response Agent** (owns `search_policy`, `Memory`, and grounded answer synthesis).
The Triage Agent would hand off `{category, valid_order_id, raw_text}` to the Investigator Agent, which would pass `{order_details, compensation_inr, risk_probability}` to the Response Agent for final customer-facing formatting.
