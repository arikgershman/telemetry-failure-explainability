# Final held-out test results

Full-set accuracy includes every test pair. Fitting accuracy includes every input that fits the context budget after reserving output tokens. Abstentions and errors count as wrong in both. Coverage measures answered inputs. Fit metrics apply to LLM conditions.

| Condition | Task | n | Mode acc. | Subtask acc. | Joint acc. | Fit n | Input fit | Fit mode acc. | Fit subtask acc. | Fit joint acc. | Coverage | Evidence supported | Macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 rules (failure only) | pick_up_object | 100 | 0.0 | 10.0 | 0.0 | – | – | – | – | – | 10.0 | 100.0 | 0.0 |
| B1 rules (failure only) | transport_object | 100 | 0.0 | 0.0 | 0.0 | – | – | – | – | – | 0.0 | – | 0.0 |
| B1 rules (failure only) | both tasks | 200 | 0.0 | 5.0 | 0.0 | – | – | – | – | – | 5.0 | 100.0 | – |
| B2 LLM, failure only | pick_up_object | 100 | 11.0 | 28.0 | 11.0 | 85 | 85.0 | 12.9 | 32.9 | 12.9 | 70.0 | 100.0 | 12.0 |
| B2 LLM, failure only | transport_object | 100 | 22.0 | 69.0 | 22.0 | 91 | 91.0 | 24.2 | 75.8 | 24.2 | 86.0 | 100.0 | 16.9 |
| B2 LLM, failure only | both tasks | 200 | 16.5 | 48.5 | 16.5 | 176 | 88.0 | 18.8 | 55.1 | 18.8 | 78.0 | 100.0 | – |
| B3 LLM, paired, no divergence | pick_up_object | 100 | 1.0 | 10.0 | 1.0 | 21 | 21.0 | 4.8 | 47.6 | 4.8 | 10.0 | 100.0 | 1.7 |
| B3 LLM, paired, no divergence | transport_object | 100 | 22.0 | 75.0 | 22.0 | 80 | 80.0 | 27.5 | 93.8 | 27.5 | 77.0 | 100.0 | 13.3 |
| B3 LLM, paired, no divergence | both tasks | 200 | 11.5 | 42.5 | 11.5 | 101 | 50.5 | 22.8 | 84.2 | 22.8 | 43.5 | 100.0 | – |
| Main (base model) | pick_up_object | 100 | 9.0 | 12.0 | 9.0 | 21 | 21.0 | 42.9 | 57.1 | 42.9 | 12.0 | 100.0 | 13.0 |
| Main (base model) | transport_object | 100 | 22.0 | 78.0 | 22.0 | 78 | 78.0 | 28.2 | 100.0 | 28.2 | 78.0 | 100.0 | 12.1 |
| Main (base model) | both tasks | 200 | 15.5 | 45.0 | 15.5 | 99 | 49.5 | 31.3 | 90.9 | 31.3 | 45.0 | 100.0 | – |
| Main + R09 DPO adapter | pick_up_object | 100 | 11.0 | 17.0 | 11.0 | 21 | 21.0 | 52.4 | 81.0 | 52.4 | 17.0 | 100.0 | 15.3 |
| Main + R09 DPO adapter | transport_object | 100 | 22.0 | 78.0 | 22.0 | 78 | 78.0 | 28.2 | 100.0 | 28.2 | 78.0 | 100.0 | 13.4 |
| Main + R09 DPO adapter | both tasks | 200 | 16.5 | 47.5 | 16.5 | 99 | 49.5 | 33.3 | 96.0 | 33.3 | 47.5 | 100.0 | – |

Grouped (initial-condition) bootstrap intervals are in each eval/*/<task>/metrics.json.
