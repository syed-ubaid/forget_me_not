# forget_me_not 🧠

> A Machine Learning & Machine Unlearning toolkit — train models, then surgically remove the influence of specific data points. Built for GDPR compliance, privacy research, and exploring the frontier of trustworthy AI.

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

---

## What is Machine Unlearning?

When a user exercises their **"right to be forgotten"** (GDPR Article 17), it's not enough to delete their data from your database — their data may still be embedded in your ML model's weights.

**Machine Unlearning** is the process of removing the influence of specific training samples from an already-trained model — without retraining from scratch on the full dataset.

---

## Features

- 🎯 **Three unlearning strategies** with different speed/accuracy trade-offs
- 🔍 **Membership Inference Attack (MIA) verification** — quantify how well unlearning worked
- 📊 **Benchmark mode** — compare all strategies side-by-side
- 💾 **Model persistence** — save/load trained models with forget-set metadata
- 🖥️ **Clean CLI** — `train`, `unlearn`, `evaluate`, `benchmark`

---

## Installation

```bash
git clone https://github.com/syed-ubaid/forget_me_not.git
cd forget_me_not
pip install -r requirements.txt
```

---

## Quick Start

```bash
# 1. Train the original model (includes 50 "forget" samples)
python cli.py train

# 2. Apply unlearning
python cli.py unlearn --strategy retrain          # Exact (gold standard)
python cli.py unlearn --strategy gradient-ascent  # Fast approximate
python cli.py unlearn --strategy sisa             # Sharded retrain

# 3. Verify unlearning via Membership Inference Attack
python cli.py evaluate

# 4. Benchmark all strategies
python cli.py benchmark
```

---

## Unlearning Strategies

| Strategy | Type | Speed | Exactness | Description |
|----------|------|-------|-----------|-------------|
| **Naive Retrain** | Exact | 🐢 Slow | ✅ Perfect | Retrain from scratch on retain set. Gold standard baseline. |
| **Gradient Ascent** | Approximate | ⚡ Fast | ⚠️ Near-exact | Maximise loss on forget samples, then stabilise on retain set. No retraining needed. |
| **SISA** | Hybrid | 🚀 Fast | ✅ Exact per-shard | Partition into shards; only retrain the affected shard (inspired by [Bourtoule et al., 2021](https://arxiv.org/abs/1912.03817)). |

---

## How Verification Works

We use a **Membership Inference Attack (MIA)** as a proxy metric:

- A well-trained model is more *confident* on training data than on unseen data
- After unlearning, the model should show *similar confidence* on forget-set samples as on unseen test samples
- **MIA Advantage** = |avg confidence on forget set − avg confidence on test set|
  - `< 0.02` → ✅ UNLEARNED
  - `0.02–0.08` → ⚠️ PARTIAL
  - `> 0.08` → ❌ NOT UNLEARNED

### Example benchmark output

```
Strategy                     Test Acc    MIA Adv  Verdict
--------------------------------------------------------------------------------
Original                       0.8800     0.1120  ❌ NOT UNLEARNED
Naive Retrain                  0.8750     0.0050  ✅ UNLEARNED
Gradient Ascent                0.8600     0.0310  ⚠️  PARTIAL
SISA                           0.8750     0.0060  ✅ UNLEARNED
```

---

## Architecture

```
forget_me_not/
├── data_utils.py    # Dataset generation & train/forget/test splitting
├── train.py         # Logistic Regression training + model persistence
├── unlearn.py       # Unlearning strategies: Naive Retrain, Gradient Ascent, SISA
├── evaluate.py      # MIA-based unlearning verification
├── cli.py           # argparse CLI: train | unlearn | evaluate | benchmark
└── requirements.txt
```

---

## Use Cases

- **GDPR "right to be forgotten"** — comply with deletion requests that reach your ML models
- **Removing poisoned data** — erase the influence of discovered malicious training samples
- **Privacy auditing** — quantify how much a model "knows" about specific individuals
- **Research** — explore the frontier of trustworthy and auditable AI systems

---

## References

- Bourtoule et al. (2021) — [Machine Unlearning (SISA)](https://arxiv.org/abs/1912.03817)
- Cao & Yang (2015) — [Towards Making Systems Forget with Machine Unlearning](https://ieeexplore.ieee.org/document/7163042)
- Shokri et al. (2017) — [Membership Inference Attacks](https://arxiv.org/abs/1610.05820)

---

## License

MIT © [Syed Ubaid](https://github.com/syed-ubaid)
