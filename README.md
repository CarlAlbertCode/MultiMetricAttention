# Multi-Metric Attention

A tiny experimental repo exploring whether **transformer attention could benefit from using more than one similarity metric instead of just the dot product**.

This started as a quick idea I wanted to test one evening. I hacked together a small transformer, swapped the attention scoring rule, and ran a few controlled experiments. Nothing polished here — just a small playground to see what happens when you let attention choose between different geometric comparisons. 🧪

Think of it as an **unfinished research notebook in repo form** rather than a final project.

The whole repo is intentionally built around a **single standalone Python file**: `multi_metric_attention.py`.

I coded it in a very straight way on purpose, so you can open one file, read everything end to end, and just run it directly without needing to navigate a full package structure.

---

# Idea

Standard transformer attention compares tokens using a **scaled dot product**:

```
score = q · k
```

That implicitly assumes that **vector alignment** is the best way to measure relevance.

This project tests a simple variation:

Instead of a single comparison rule, the model learns a **mixture of similarity metrics**:

* dot product
* cosine similarity
* negative squared distance

Each query position learns how much to weight each metric.

Conceptually:

```
score = w1 * dot(q, k)
      + w2 * cosine(q, k)
      + w3 * (-||q - k||²)
```

where `w1, w2, w3` are learned by a small router network.

The goal was simply to see:

> Does giving attention a richer notion of similarity change behavior in small models?

---

# What This Repo Contains

A **tiny transformer implementation** with two attention variants, all contained in one standalone script:

1. **Standard attention**
   scaled dot-product scoring

2. **Multi-Metric Attention**
   learned mixture of dot / cosine / distance

The repo also includes a small **synthetic associative recall task** used to test whether attention retrieves the correct key–value pair.

Example sequence:

```
[BOS, A, 7, C, 3, B, 9, SEP, C]
```

The model must predict:

```
3
```

This task is useful because it isolates **retrieval behavior** inside attention.

---

# Diagnostics

Instead of only measuring accuracy, the code also tracks:

### Metric usage

How often the multi-metric attention relies on:

* dot product
* cosine similarity
* distance

### Attention entropy

How diffuse or concentrated attention becomes.

### Retrieval distance accuracy

Accuracy bucketed by how far the correct key-value pair is from the query.

Example buckets:

```
d<=4
5–8
9–12
13–20
21+
```

This helps understand **how attention behaves**, not just whether it works.

---

# Current Results (Tiny Models)

On the small experiments so far:

* Multi-metric attention shows **slightly higher in-distribution accuracy**
* But **worse out-of-distribution generalization**
* And **slightly higher attention entropy**

This suggests the richer similarity function may help **local fitting**, but does not automatically produce better retrieval rules.

---

# Status

Very early exploration.

This repo was written quickly as a **fun experiment** and still needs:

* cleaner experiments
* more tasks
* longer context tests
* proper ablations
* better visualizations

In other words, treat it like a **scratchpad repo** rather than a finished research project.

---

# Running the Experiment

Install dependencies:

```
pip install torch
```

Run:

```
python3 multi_metric_attention.py
```

Because the repo is just one straight standalone file, it is also easy to run in **Google Colab**.

For example, in Colab you can clone the repo or upload the file, then run:

```
!pip install torch
!python multi_metric_attention.py
```

The script will:

1. Train a small transformer with standard attention
2. Train another with multi-metric attention
3. Evaluate both on ID and OOD regimes
4. Print diagnostic metrics

Expected runtime:

* CPU: ~20 minutes
* GPU: ~5 minutes

---

# Why This Exists

Mostly curiosity.

I wanted to test a simple question:

> If we relax the assumption that attention must use a single similarity rule, does anything interesting happen?

The answer so far is:

"Yes, behavior changes — but not necessarily in the direction you expect."

Which is already interesting.

---

# Possible Next Steps

If I continue this idea later, the next things worth exploring would be:

* **metric specialization per head**
* **shortlist + rerank attention**
* **top-k sparse attention with metric gating**
* tests on **language modeling tasks**
* larger context lengths

But for now this repo is just a **small experimental sandbox**. 🚧

---

# License

MIT

---

If you’re curious or have ideas, feel free to fork and play with it.
