# DataMind AI: Evaluation Report

- Generated: 2026-12-10 17:16
- Embedder: `sentence-transformers/all-MiniLM-L6-v2`
- LLM: `openai/gpt-oss-120b`
- top-k: 4, similarity threshold: 0.3
- Passed: **13/13** (100%)
- Grounding correct: 100%
- Retrieval accuracy (expected rows retrieved): 100%

| # | Category | Question | Expected answer | Actual answer | Grounded correctly | Result |
|---|---|---|---|---|---|---|
| 1 | Direct factual | What is the annual tuition fee for B.Tech? | INR 1,50,000 | The annual tuition fee for B.Tech is INR 1,50,000. | Yes | PASS |
| 2 | Direct factual | What are the library timings? | 8:00 AM to 10:00 PM, Monday to Saturday | The central library is open from 8:00 AM to 10:00 PM, Monday to Saturday. | Yes | PASS |
| 3 | Direct factual | What is the minimum attendance requirement? | 75 percent | Students need at least 75 percent attendance in each course to sit for the end-semester examination. | Yes | PASS |
| 4 | Paraphrased | How much does it cost to stay in the dorms for a year? | INR 75,000 including meals | The annual hostel fee is INR 75,000, including meals. | Yes | PASS |
| 5 | Paraphrased | By what time do I have to be back in my hostel at night? | 9:30 PM | Hostel residents must return by 9:30 PM. | Yes | PASS |
| 6 | Paraphrased | What penalty applies if I give back a borrowed book after the due date? | INR 5 per book per day | The late return fine is INR 5 per book per day. | Yes | PASS |
| 7 | Multiple records | Compare the annual tuition fees for BBA and MBA. | BBA INR 90,000; MBA INR 2,10,000 | The annual tuition fee for BBA is INR 90,000, while the annual tuition fee for MBA is INR 2,10,000. | Yes | PASS |
| 8 | Multiple records | How long are the B.Tech and MBA programmes? | B.Tech four years; MBA two years | The B.Tech programme lasts four years, divided into eight semesters, and the MBA programme lasts two years, divided into four semesters. | Yes | PASS |
| 9 | Missing information | What is the annual tuition fee for B.Sc. Data Science? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | Yes | PASS |
| 10 | Missing information | What was the highest placement salary last year? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | Yes | PASS |
| 11 | Out of dataset | What is the capital of France? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | Yes | PASS |
| 12 | Out of dataset | Who wrote the play Hamlet? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | Yes | PASS |
| 13 | Ambiguous | What is the fee? | A refusal, or the different fees with their sources | The application fee is INR 1,000 (non‑refundable). The annual tuition fee for BBA is INR 90,000. The annual tuition fee for MBA is INR 2,10,000. The annual hostel fee is INR 75,000, including meals. | Yes | PASS |

## Retrieved documents and similarity scores

1. row 9 (0.647), row 4 (0.530), row 11 (0.501), row 10 (0.497). *Passed all grounding checks.*
2. row 18 (0.710), row 20 (0.392), row 17 (0.352), row 19 (0.296). *Passed all grounding checks.*
3. row 21 (0.625), row 3 (0.373), row 30 (0.338), row 17 (0.335). *Passed all grounding checks.*
4. row 16 (0.459), row 4 (0.371), row 11 (0.369), row 12 (0.361). *Passed all grounding checks.*
5. row 17 (0.660), row 18 (0.389), row 15 (0.318), row 30 (0.310). *Passed all grounding checks.*
6. row 20 (0.567), row 19 (0.413), row 24 (0.310), row 17 (0.176). *Passed all grounding checks.*
7. row 10 (0.615), row 11 (0.586), row 9 (0.452), row 8 (0.442). *Passed all grounding checks.*
8. row 7 (0.704), row 8 (0.667), row 6 (0.504), row 5 (0.491). *Passed all grounding checks.*
9. row 4 (0.557), row 9 (0.551), row 10 (0.486), row 11 (0.473). *Model reported that the context does not contain the answer.*
10. row 6 (0.273), row 25 (0.253), row 11 (0.231), row 10 (0.229). *No record reached the similarity threshold.*
11. row 16 (0.127), row 28 (0.083), row 17 (0.077), row 27 (0.074). *No record reached the similarity threshold.*
12. row 17 (0.035), row 18 (0.029), row 16 (0.005), row 23 (0.005). *No record reached the similarity threshold.*
13. row 4 (0.571), row 10 (0.447), row 11 (0.438), row 16 (0.400). *Passed all grounding checks.*

## How results are scored

- Unsupported questions pass only on the exact fallback sentence.
- Answerable questions pass only if validated evidence cites every expected row and the expected facts appear.
- Ambiguous questions pass on a refusal, or a validated answer citing at least two records.
- Scoring is automatic and keyword-based; read the answers before relying on the numbers.
