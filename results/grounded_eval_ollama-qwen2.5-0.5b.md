Grounded-generation eval `ollama-qwen2.5-0.5b` (qwen2.5:0.5b Q4 via Ollama, local CPU, balanced 30-question subset (every 2nd)), scored 2026-12-11T09:43:28.827693+00:00.

30 questions (20 answerable, 10 unanswerable); retrieval: hybrid/structure, k=3, over 5,033 `structure` chunks from 58 docs. Median generation time 132.49 s/question.

| Metric | Value (95% Wilson CI) |
| --- | ---: |
| Refusal accuracy (all questions) | 0.5667 (0.39-0.73) |
| Refusal recall (unanswerable correctly declined) | 0.0000 (0.00-0.28) |
| False refusal rate (answerable declined) | 0.1500 (0.05-0.36) |
| Gold passage in the k contexts (retrieval) | 0.7500 (0.53-0.89) |
| Answers with >= 1 valid citation | 0.2353 (0.10-0.47) |
| Citation precision (cited chunks that hold the gold span) | 0.0000 (0.00-0.39) |
| Citation recall (answers citing the gold chunk) | 0.0000 (0.00-0.18) |
| Citation recall when gold was retrieved | 0.0000 (0.00-0.24) |
| Sentence support rate (lexical, cited chunks) | 0.9615 (0.81-0.99) |
| Fully faithful answers (all sentences + numbers supported) | 0.8462 (0.58-0.96) |
| Answers with every number found in cited text | 0.9412 (0.73-0.99) |
| Mean sentence-level faithfulness | 0.9231 |
| Out-of-range citations (total) | 0 |
