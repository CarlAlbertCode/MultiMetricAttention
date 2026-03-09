import math
import random
from collections import defaultdict
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# Single-file experiment.
# Run directly with: python3 multi_metric_attention.py


# Reproducibility helpers

def set_seed(seed: int) -> None:
    # Make runs reproducible across Python and PyTorch.
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_params(model: nn.Module) -> int:
    # Count all model parameters so both variants stay comparable.
    return sum(p.numel() for p in model.parameters())


# Synthetic associative recall task
#
# Sequence format:
#   [BOS, k1, v1, k2, v2, ..., SEP, query_key]
#
# The model must predict the value paired with query_key.
# Example:
#   [BOS, A, 7, C, 3, B, 9, SEP, C]
# Target:
#   3


@dataclass
class TaskConfig:
    n_keys: int = 48
    n_vals: int = 48
    train_pairs_min: int = 2
    train_pairs_max: int = 10
    test_pairs_id: int = 10
    test_pairs_ood: int = 20
    bos_token: int = 0
    sep_token: int = 1


class AssocRecallGenerator:
    # Generate batches for the associative recall task.

    def __init__(self, cfg: TaskConfig):
        self.cfg = cfg

        # Vocabulary layout:
        # 0 = BOS
        # 1 = SEP
        # 2..(2+n_keys-1) = keys
        # remaining tokens = values
        self.key_offset = 2
        self.val_offset = 2 + cfg.n_keys
        self.vocab_size = 2 + cfg.n_keys + cfg.n_vals

    def sample_batch(
        self,
        batch_size: int,
        pairs_min: int,
        pairs_max: int,
        device: torch.device,
        return_meta: bool = False,
    ):
        # Create one batch of synthetic sequences.
        # If return_meta is True, also return retrieval metadata.
        sequences = []
        targets = []
        metas = []
        max_len = 0

        for _ in range(batch_size):
            # Number of key-value pairs in this sample.
            n_pairs = random.randint(pairs_min, pairs_max)

            # Keys are unique within the sample.
            keys = random.sample(range(self.cfg.n_keys), n_pairs)

            # Values may repeat.
            vals = [random.randrange(self.cfg.n_vals) for _ in range(n_pairs)]

            # Pick one pair to query at the end.
            q_idx = random.randrange(n_pairs)
            q_key = keys[q_idx]
            target_val = vals[q_idx]

            seq = [self.cfg.bos_token]

            val_positions = []

            # Add interleaved key-value pairs.
            for k, v in zip(keys, vals):
                seq.append(self.key_offset + k)

                val_positions.append(len(seq))
                seq.append(self.val_offset + v)

            sep_pos = len(seq)
            seq.append(self.cfg.sep_token)

            query_pos = len(seq)
            seq.append(self.key_offset + q_key)

            sequences.append(seq)
            targets.append(self.val_offset + target_val)
            max_len = max(max_len, len(seq))

            # Retrieval distance is how far back the correct value is.
            metas.append(
                {
                    "n_pairs": n_pairs,
                    "query_pos": query_pos,
                    "target_val_pos": val_positions[q_idx],
                    "retrieval_distance": query_pos - val_positions[q_idx],
                    "sep_pos": sep_pos,
                }
            )

        # Pad sequences to the longest item in the batch.
        x = torch.zeros(batch_size, max_len, dtype=torch.long, device=device)
        mask = torch.zeros(batch_size, max_len, dtype=torch.bool, device=device)

        for i, seq in enumerate(sequences):
            seq_tensor = torch.tensor(seq, dtype=torch.long, device=device)
            x[i, : len(seq)] = seq_tensor
            mask[i, : len(seq)] = True

        y = torch.tensor(targets, dtype=torch.long, device=device)

        if return_meta:
            return x, mask, y, metas
        return x, mask, y


# Attention module
#
# Variants:
# - standard: scaled dot-product attention
# - multi_metric: learned mixture of dot, cosine, and distance


class MultiMetricAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        variant: str = "standard",
    ):
        super().__init__()
        assert d_model % n_heads == 0
        assert variant in {"standard", "multi_metric"}

        self.variant = variant
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

        if self.variant == "multi_metric":
            # Router outputs weights for [dot, cosine, distance].
            self.metric_router = nn.Linear(self.head_dim, 3)

            # Per-head bias lets each head lean toward a metric family.
            self.metric_bias = nn.Parameter(torch.zeros(n_heads, 3))

        # Saved after forward passes for diagnostics.
        self.last_metric_gates = None
        self.last_attention = None

    def _compute_scores(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        # q and k have shape [B, H, T, D].

        # Standard scaled dot-product score.
        dot = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if self.variant == "standard":
            self.last_metric_gates = None
            return dot

        # Cosine similarity.
        q_normalized = F.normalize(q, p=2.0, dim=-1, eps=1e-6)
        k_normalized = F.normalize(k, p=2.0, dim=-1, eps=1e-6)
        cosine = torch.matmul(q_normalized, k_normalized.transpose(-2, -1))

        # Negative squared Euclidean distance scaled by head width.
        q_sq = (q * q).sum(dim=-1, keepdim=True)
        k_sq = (k * k).sum(dim=-1).unsqueeze(-2)
        negative_squared_distance = -(
            q_sq + k_sq - 2.0 * torch.matmul(q, k.transpose(-2, -1))
        ) / max(self.head_dim, 1)

        # Query-dependent metric mixture.
        # gate_logits shape: [B, H, T, 3]
        gate_logits = self.metric_router(q) + self.metric_bias.unsqueeze(0).unsqueeze(2)
        gates = F.softmax(gate_logits, dim=-1)

        self.last_metric_gates = gates.detach()

        # stacked shape: [B, H, T, T, 3]
        stacked = torch.stack([dot, cosine, negative_squared_distance], dim=-1)

        # Each query position picks its own metric mix.
        scores = (stacked * gates.unsqueeze(-2)).sum(dim=-1)
        return scores

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        # x shape: [B, T, C]
        # pad_mask shape: [B, T], True where the token is valid.
        batch_size, seq_len, channels = x.shape

        # Project once, then split into Q, K, and V.
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        # Reshape into multi-head format: [B, T, H, D] -> [B, H, T, D].
        q = q.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = self._compute_scores(q, k)

        # Causal attention only sees the current position and the past.
        causal = torch.tril(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool))

        # Valid positions must satisfy:
        # 1. the key is not padding
        # 2. the causal mask is respected
        valid = pad_mask[:, None, None, :] & causal[None, None, :, :]
        scores = scores.masked_fill(~valid, float("-inf"))

        # Convert scores to probabilities.
        attention = F.softmax(scores, dim=-1)
        self.last_attention = attention.detach()

        attention = self.drop(attention)

        # Weighted sum of values.
        y = torch.matmul(attention, v)

        # Restore the original [B, T, C] layout.
        y = y.transpose(1, 2).contiguous().view(batch_size, seq_len, channels)
        y = self.out(y)
        y = self.drop(y)
        return y


# Transformer block


class Block(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_ratio: int = 4,
        dropout: float = 0.1,
        attention_variant: str = "standard",
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiMetricAttention(
            d_model,
            n_heads,
            dropout=dropout,
            variant=attention_variant,
        )
        self.ln2 = nn.LayerNorm(d_model)

        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_ratio * d_model),
            nn.GELU(),
            nn.Linear(mlp_ratio * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), pad_mask)
        x = x + self.mlp(self.ln2(x))
        return x


# Tiny transformer


class TinyTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_len: int,
        d_model: int = 192,
        n_layers: int = 4,
        n_heads: int = 6,
        mlp_ratio: int = 4,
        dropout: float = 0.1,
        attention_variant: str = "standard",
    ):
        super().__init__()
        self.attention_variant = attention_variant
        self.n_layers = n_layers

        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)

        self.blocks = nn.ModuleList(
            [
                Block(
                    d_model=d_model,
                    n_heads=n_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    attention_variant=attention_variant,
                )
                for _ in range(n_layers)
            ]
        )

        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = x.shape
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, seq_len)

        hidden = self.tok(x) + self.pos(positions)

        for block in self.blocks:
            hidden = block(hidden, pad_mask)

        hidden = self.ln_f(hidden)
        logits = self.head(hidden)
        return logits


# Diagnostics


def attention_entropy(attention: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    # attention shape: [B, H, T, T]
    # Returns entropy per query position with shape [B, H, T].
    probabilities = attention.clamp_min(eps)
    return -(probabilities * probabilities.log()).sum(dim=-1)


@torch.no_grad()
def evaluate_basic(
    model: nn.Module,
    generator: AssocRecallGenerator,
    device: torch.device,
    batch_size: int,
    batches: int,
    pairs_min: int,
    pairs_max: int,
):
    # Basic evaluation that returns loss and accuracy only.
    model.eval()

    total = 0
    correct = 0
    total_loss = 0.0

    for _ in range(batches):
        x, mask, y = generator.sample_batch(batch_size, pairs_min, pairs_max, device)
        logits = model(x, mask)
        last_logits = logits[:, -1, :]

        loss = F.cross_entropy(last_logits, y)
        predictions = last_logits.argmax(dim=-1)

        total += y.numel()
        correct += (predictions == y).sum().item()
        total_loss += loss.item() * y.numel()

    return total_loss / total, correct / total


@torch.no_grad()
def collect_diagnostics(
    model: nn.Module,
    generator: AssocRecallGenerator,
    device: torch.device,
    batch_size: int,
    batches: int,
    pairs_min: int,
    pairs_max: int,
):
    # Full evaluation with:
    # - loss
    # - accuracy
    # - average attention entropy
    # - metric usage for the multi-metric model
    # - accuracy bucketed by retrieval distance
    model.eval()

    total = 0
    correct = 0
    total_loss = 0.0

    metric_sum = torch.zeros(3, device=device)
    metric_count = 0.0

    entropy_sum = 0.0
    entropy_count = 0.0

    dist_bucket_correct = defaultdict(int)
    dist_bucket_total = defaultdict(int)

    for _ in range(batches):
        x, mask, y, metas = generator.sample_batch(
            batch_size,
            pairs_min,
            pairs_max,
            device,
            return_meta=True,
        )

        logits = model(x, mask)
        last_logits = logits[:, -1, :]

        loss = F.cross_entropy(last_logits, y)
        predictions = last_logits.argmax(dim=-1)
        batch_correct = predictions == y

        total += y.numel()
        correct += batch_correct.sum().item()
        total_loss += loss.item() * y.numel()

        # Accuracy by retrieval distance.
        for i, meta in enumerate(metas):
            distance = meta["retrieval_distance"]

            if distance <= 4:
                bucket = "d<=4"
            elif distance <= 8:
                bucket = "5-8"
            elif distance <= 12:
                bucket = "9-12"
            elif distance <= 20:
                bucket = "13-20"
            else:
                bucket = "21+"

            dist_bucket_total[bucket] += 1
            dist_bucket_correct[bucket] += int(batch_correct[i].item())

        # Attention entropy.
        for block in model.blocks:
            attention = block.attn.last_attention
            if attention is None:
                continue

            entropy = attention_entropy(attention)

            # Only count valid query positions.
            valid_queries = mask[:, None, :].float()
            entropy = entropy * valid_queries

            entropy_sum += entropy.sum().item()
            entropy_count += valid_queries.sum().item() * attention.shape[1]

        # Metric usage for the multi-metric variant.
        if model.attention_variant == "multi_metric":
            for block in model.blocks:
                gates = block.attn.last_metric_gates
                if gates is None:
                    continue

                valid_queries = mask[:, None, :, None].float()
                metric_sum += (gates * valid_queries).sum(dim=(0, 1, 2))
                metric_count += valid_queries.sum().item() * gates.shape[1]

    result = {
        "loss": total_loss / total,
        "acc": correct / total,
        "attention_entropy": entropy_sum / max(entropy_count, 1.0),
        "distance_buckets": {
            bucket: (
                dist_bucket_correct[bucket] / dist_bucket_total[bucket]
                if dist_bucket_total[bucket] > 0
                else 0.0
            )
            for bucket in ["d<=4", "5-8", "9-12", "13-20", "21+"]
        },
    }

    if model.attention_variant == "multi_metric":
        result["metric_usage"] = (metric_sum / max(metric_count, 1.0)).detach().cpu().tolist()
    else:
        result["metric_usage"] = None

    return result


# Training


def train_model(
    model: nn.Module,
    generator: AssocRecallGenerator,
    device: torch.device,
    steps: int = 1500,
    batch_size: int = 96,
    lr: float = 3e-4,
    warmup: int = 100,
) -> None:
    # Train one model with AdamW, warmup, cosine decay, and gradient clipping.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )

    def lr_at(step: int) -> float:
        if step < warmup:
            return lr * (step + 1) / warmup

        progress = (step - warmup) / max(1, steps - warmup)
        return 0.5 * lr * (1.0 + math.cos(math.pi * progress))

    for step in range(steps):
        curr_lr = lr_at(step)
        for group in optimizer.param_groups:
            group["lr"] = curr_lr

        model.train()

        x, mask, y = generator.sample_batch(
            batch_size=batch_size,
            pairs_min=generator.cfg.train_pairs_min,
            pairs_max=generator.cfg.train_pairs_max,
            device=device,
        )

        logits = model(x, mask)
        loss = F.cross_entropy(logits[:, -1, :], y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        # Prevent occasional gradient spikes.
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        optimizer.step()

        if step % 200 == 0 or step == steps - 1:
            _, id_acc = evaluate_basic(
                model,
                generator,
                device,
                batch_size=batch_size,
                batches=25,
                pairs_min=generator.cfg.train_pairs_min,
                pairs_max=generator.cfg.test_pairs_id,
            )

            _, ood_acc = evaluate_basic(
                model,
                generator,
                device,
                batch_size=batch_size,
                batches=25,
                pairs_min=generator.cfg.test_pairs_ood,
                pairs_max=generator.cfg.test_pairs_ood,
            )

            print(
                f"step={step:4d} "
                f"train_loss={loss.item():.4f} "
                f"id_acc={id_acc:.4f} "
                f"ood_acc={ood_acc:.4f}"
            )


# Output formatting


def print_diag_block(name: str, diag: dict) -> None:
    print(f"{name}:")
    print(f"  loss={diag['loss']:.4f} acc={diag['acc']:.4f}")
    print(f"  attention_entropy={diag['attention_entropy']:.4f}")

    if diag["metric_usage"] is not None:
        dot_weight, cosine_weight, distance_weight = diag["metric_usage"]
        print(
            "  metric_usage [dot, cosine, distance] = "
            f"[{dot_weight:.4f}, {cosine_weight:.4f}, {distance_weight:.4f}]"
        )

    print("  acc_by_retrieval_distance:")
    for bucket, value in diag["distance_buckets"].items():
        print(f"    {bucket:>5s}: {value:.4f}")


# Experiment driver


def run_one(seed: int) -> dict:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = TaskConfig()
    generator = AssocRecallGenerator(config)

    # Long enough to fit both train and OOD sequences.
    max_len = 1 + 2 * config.test_pairs_ood + 2

    standard_model = TinyTransformer(
        vocab_size=generator.vocab_size,
        max_len=max_len,
        d_model=192,
        n_layers=4,
        n_heads=6,
        dropout=0.1,
        attention_variant="standard",
    ).to(device)

    multi_metric_model = TinyTransformer(
        vocab_size=generator.vocab_size,
        max_len=max_len,
        d_model=192,
        n_layers=4,
        n_heads=6,
        dropout=0.1,
        attention_variant="multi_metric",
    ).to(device)

    print(
        f"seed={seed} "
        f"standard_params={count_params(standard_model)} "
        f"multi_metric_params={count_params(multi_metric_model)}"
    )

    print("\nTraining standard attention")
    train_model(standard_model, generator, device)

    print("\nTraining multi-metric attention")
    train_model(multi_metric_model, generator, device)

    standard_id = collect_diagnostics(
        standard_model,
        generator,
        device,
        batch_size=96,
        batches=50,
        pairs_min=config.train_pairs_min,
        pairs_max=config.test_pairs_id,
    )
    standard_ood = collect_diagnostics(
        standard_model,
        generator,
        device,
        batch_size=96,
        batches=50,
        pairs_min=config.test_pairs_ood,
        pairs_max=config.test_pairs_ood,
    )

    multi_metric_id = collect_diagnostics(
        multi_metric_model,
        generator,
        device,
        batch_size=96,
        batches=50,
        pairs_min=config.train_pairs_min,
        pairs_max=config.test_pairs_id,
    )
    multi_metric_ood = collect_diagnostics(
        multi_metric_model,
        generator,
        device,
        batch_size=96,
        batches=50,
        pairs_min=config.test_pairs_ood,
        pairs_max=config.test_pairs_ood,
    )

    print("\nDiagnostics for STANDARD ATTENTION")
    print_diag_block("STANDARD ID", standard_id)
    print_diag_block("STANDARD OOD", standard_ood)

    print("\nDiagnostics for MULTI-METRIC ATTENTION")
    print_diag_block("MULTI-METRIC ID", multi_metric_id)
    print_diag_block("MULTI-METRIC OOD", multi_metric_ood)

    return {
        "seed": seed,
        "standard_id_acc": standard_id["acc"],
        "standard_ood_acc": standard_ood["acc"],
        "multi_metric_id_acc": multi_metric_id["acc"],
        "multi_metric_ood_acc": multi_metric_ood["acc"],
        "multi_metric_id_metric_usage": multi_metric_id["metric_usage"],
        "multi_metric_ood_metric_usage": multi_metric_ood["metric_usage"],
        "standard_id_entropy": standard_id["attention_entropy"],
        "standard_ood_entropy": standard_ood["attention_entropy"],
        "multi_metric_id_entropy": multi_metric_id["attention_entropy"],
        "multi_metric_ood_entropy": multi_metric_ood["attention_entropy"],
    }


def main() -> None:
    seeds = [42, 43, 44]
    results = []

    for seed in seeds:
        print("\n" + "=" * 80)
        results.append(run_one(seed))

    print("\nFINAL RESULTS")
    for row in results:
        print(row)

    mean_standard_id = sum(r["standard_id_acc"] for r in results) / len(results)
    mean_standard_ood = sum(r["standard_ood_acc"] for r in results) / len(results)
    mean_multi_metric_id = sum(r["multi_metric_id_acc"] for r in results) / len(results)
    mean_multi_metric_ood = sum(r["multi_metric_ood_acc"] for r in results) / len(results)

    mean_standard_id_entropy = sum(r["standard_id_entropy"] for r in results) / len(results)
    mean_standard_ood_entropy = sum(r["standard_ood_entropy"] for r in results) / len(results)
    mean_multi_metric_id_entropy = sum(r["multi_metric_id_entropy"] for r in results) / len(results)
    mean_multi_metric_ood_entropy = sum(r["multi_metric_ood_entropy"] for r in results) / len(results)

    print("\nMEAN")
    print(f"standard_id_acc            = {mean_standard_id:.4f}")
    print(f"standard_ood_acc           = {mean_standard_ood:.4f}")
    print(f"multi_metric_id_acc        = {mean_multi_metric_id:.4f}")
    print(f"multi_metric_ood_acc       = {mean_multi_metric_ood:.4f}")
    print(f"standard_id_entropy        = {mean_standard_id_entropy:.4f}")
    print(f"standard_ood_entropy       = {mean_standard_ood_entropy:.4f}")
    print(f"multi_metric_id_entropy    = {mean_multi_metric_id_entropy:.4f}")
    print(f"multi_metric_ood_entropy   = {mean_multi_metric_ood_entropy:.4f}")


if __name__ == "__main__":
    main()
