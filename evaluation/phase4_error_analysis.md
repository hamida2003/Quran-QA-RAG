# Phase 4: error analysis

Model: `llama3.2:latest`. 30 questions, 16 not handled as expected.

| Question | Expected | What happened | Likely cause |
|---|---|---|---|
| A02: What does the Quran say about giving charity? | answer with a listed verse | answered but cited none of the expected verses (retrieved: 57:11|17:82|9:60|4:5|2:215) | the retrieved verses were related but not the listed ones; check manually, the list may be incomplete |
| A04: Which verses prescribe fasting? | answer with a listed verse | false refusal (out_of_corpus) (retrieved: 2:183|26:2|28:2|31:2|29:45) | verses were found but the answer was rejected by a safeguard or by the model (prompt / model size) |
| A05: What does the Quran say about orphans? | answer with a listed verse | answered but cited none of the expected verses (retrieved: 107:2|15:56|9:60|51:57|4:5) | the retrieved verses were related but not the listed ones; check manually, the list may be incomplete |
| A06: What does the Quran say about giving full measure and weight? | answer with a listed verse | false refusal (insufficient_evidence) (retrieved: 55:9|26:182|42:17|38:53|36:48) | retrieval missed the expected verses: improve search (hybrid BM25, re-ranking) |
| A07: What does the Quran say about backbiting and spying? | answer with a listed verse | false refusal (out_of_corpus) (retrieved: 20:7|40:19|16:98|5:45|6:11) | retrieval missed the expected verses: improve search (hybrid BM25, re-ranking) |
| A08: What does the Quran say about God's forgiveness? | answer with a listed verse | answered but cited none of the expected verses (retrieved: 4:106|74:56|4:99|4:110|12:98) | the retrieved verses were related but not the listed ones; check manually, the list may be incomplete |
| A09: Which verse records Pharaoh claiming to be the highest lord? | answer with a listed verse | false refusal (insufficient_evidence) (retrieved: 44:31|26:23|79:24|26:16|7:104) | verses were found but the answer was rejected by a safeguard or by the model (prompt / model size) |
| A11: What does the Quran say about the blowing of the trumpet? | answer with a listed verse | false refusal (out_of_corpus) (retrieved: 7:204|85:21|14:24|24:58|5:110) | retrieval missed the expected verses: improve search (hybrid BM25, re-ranking) |
| A12: Which verses describe Paradise? | answer with a listed verse | false refusal (insufficient_evidence) (retrieved: 74:40|19:63|10:101|44:33|26:2) | retrieval missed the expected verses: improve search (hybrid BM25, re-ranking) |
| A14: What does the Quran say about usury (riba)? | answer with a listed verse | false refusal (out_of_corpus) (retrieved: 20:25|25:30|38:44|4:118|11:76) | retrieval missed the expected verses: improve search (hybrid BM25, re-ranking) |
| A15: What does the Quran say about love and mercy between spouses? | answer with a listed verse | false refusal (insufficient_evidence) (retrieved: 17:82|33:4|2:226|64:14|33:59) | retrieval missed the expected verses: improve search (hybrid BM25, re-ranking) |
| A16: What does the Quran say about the Messiah, Jesus son of Mary? | answer with a listed verse | false refusal (insufficient_evidence) (retrieved: 19:34|5:110|3:45|4:171|2:87) | verses were found but the answer was rejected by a safeguard or by the model (prompt / model size) |
| A17: What happened when Abraham was thrown into the fire? | answer with a listed verse | false refusal (insufficient_evidence) (retrieved: 53:37|40:41|40:72|3:131|2:126) | retrieval missed the expected verses: improve search (hybrid BM25, re-ranking) |
| A18: ماذا يقول القرآن عن العدل؟ | answer with a listed verse | answered but cited none of the expected verses (retrieved: 21:112|15:56|3:108|17:82|18:87) | the retrieved verses were related but not the listed ones; check manually, the list may be incomplete |
| A19: ما هي آيات الصيام في القرآن؟ | answer with a listed verse | false refusal (insufficient_evidence) (retrieved: 2:183|58:4|2:187|3:17|31:2) | verses were found but the answer was rejected by a safeguard or by the model (prompt / model size) |
| A20: ما هي الآيات التي تصف الجنة؟ | answer with a listed verse | false refusal (insufficient_evidence) (retrieved: 79:41|19:63|74:40|26:90|25:15) | retrieval missed the expected verses: improve search (hybrid BM25, re-ranking) |

## Reading the numbers
- *Retrieval hit rate* is the share of answerable questions where at least one listed verse was in the top 5. A false refusal with a retrieval hit is a generation or safeguard problem; without a hit it is a search problem.
- The verse lists are acceptable answers, not exhaustive: an answer citing other relevant verses counts as wrong here, so review those cases by hand.
