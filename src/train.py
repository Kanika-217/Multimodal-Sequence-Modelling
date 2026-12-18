
import time
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from tqdm import tqdm


def move_batch(batch, device):
    """Move tensors in a batch dictionary to the selected device."""
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def recall(z_hat, pool, target, exclude, ks=(1, 5)):
    """
    Compute retrieval Recall@K.

    Args:
        z_hat:  [N, D] predicted embeddings
        pool:   [M, D] candidate frame embeddings
        target: [N] indices of correct candidate frames
        exclude:[N] indices of current frames to exclude
        ks:     retrieval cutoffs
    """
    if z_hat.numel() == 0 or pool.numel() == 0:
        return {f"recall@{k}": float("nan") for k in ks}

    z_hat = F.normalize(z_hat, dim=-1)
    pool = F.normalize(pool, dim=-1)

    similarities = z_hat @ pool.T

    row_indices = torch.arange(
        len(similarities),
        device=similarities.device
    )

    similarities[row_indices, exclude] = -float("inf")

    target_scores = similarities[row_indices, target]

    ranks = (
        similarities > target_scores.unsqueeze(1)
    ).sum(dim=1)

    return {
        f"recall@{k}": (ranks < k).float().mean().item()
        for k in ks
    }


@torch.no_grad()
def evaluate(model, loader, device, pad_id):
    """Evaluate text generation loss, image prediction and retrieval."""
    model.eval()

    text_sum = 0.0
    token_count = 0

    cosine_sum = 0.0
    prediction_count = 0

    predicted_embeddings = []
    previous_embeddings = []
    candidate_pool = []
    target_indices = []
    excluded_indices = []

    offset = 0

    for batch in loader:
        batch = move_batch(batch, device)

        img, rows, z, tokens, mask = (
            batch[key]
            for key in (
                "img",
                "rows",
                "z",
                "tokens",
                "frame_mask"
            )
        )

        # Encode observed frames only.
        h = model.encode(
            img[:, :-1],
            rows[:, :-1],
            tokens[:, :-1]
        )

        # A prediction is valid when the next frame exists.
        has_next = mask[:, 1:].bool()

        z_hat = model.image_head(h)

        cosine_values = F.cosine_similarity(
            z_hat,
            z[:, 1:],
            dim=-1
        )

        if has_next.any():
            cosine_sum += cosine_values[has_next].sum().item()
            prediction_count += has_next.sum().item()

        # Text prediction evaluation.
        text_targets = tokens[:, 1:, 1:]

        # IMPORTANT:
        # text_head returns decoder states, not vocabulary logits.
        # model.text_loss applies model.text_out internally.
        text_states = model.text_head(
            h,
            tokens[:, 1:]
        )

        valid_tokens = text_targets != pad_id

        if valid_tokens.any():
            batch_text_loss = model.text_loss(
                text_states,
                text_targets,
                reduction="sum"
            )

            text_sum += batch_text_loss.item()
            token_count += valid_tokens.sum().item()

        # Retrieval candidate bookkeeping.
        lengths = mask.sum(dim=1)

        for b in range(len(z)):
            length = int(lengths[b].item())

            # Ignore stories with fewer than two frames.
            if length < 2:
                continue

            candidate_pool.append(z[b, :length])

            predicted_embeddings.append(
                z_hat[b, :length - 1]
            )

            previous_embeddings.append(
                z[b, :length - 1]
            )

            target_indices.append(
                torch.arange(
                    1,
                    length,
                    device=device
                ) + offset
            )

            excluded_indices.append(
                torch.arange(
                    0,
                    length - 1,
                    device=device
                ) + offset
            )

            offset += length

    metrics = {
        "val_text_loss": (
            text_sum / token_count
            if token_count > 0
            else float("nan")
        ),
        "val_perplexity": (
            float(np.exp(text_sum / token_count))
            if token_count > 0
            else float("nan")
        ),
        "val_image_cosine": (
            cosine_sum / prediction_count
            if prediction_count > 0
            else float("nan")
        )
    }

    if candidate_pool and predicted_embeddings:
        pool = torch.cat(candidate_pool, dim=0)
        targets = torch.cat(target_indices, dim=0)
        excludes = torch.cat(excluded_indices, dim=0)

        predictions = torch.cat(
            predicted_embeddings,
            dim=0
        )

        previous = torch.cat(
            previous_embeddings,
            dim=0
        )

        metrics.update(
            recall(
                predictions,
                pool,
                targets,
                excludes
            )
        )

        metrics.update({
            f"copy_last_{key}": value
            for key, value in recall(
                previous,
                pool,
                targets,
                excludes
            ).items()
        })

    else:
        metrics.update({
            "recall@1": float("nan"),
            "recall@5": float("nan"),
            "copy_last_recall@1": float("nan"),
            "copy_last_recall@5": float("nan")
        })

    return metrics


def train_baseline(
    model,
    train_loader,
    val_loader,
    device,
    pad_id,
    epochs=10,
    learning_rate=3e-4,
    gradient_clip=1.0
):
    """
    Train the baseline NextFrameGRU.

    Returns:
        model: trained model
        history: per-epoch metrics
    """
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate
    )

    history = []

    for epoch in range(1, epochs + 1):
        model.train()

        start_time = time.time()

        text_sum = 0.0
        image_sum = 0.0
        batches = 0

        for batch in tqdm(
            train_loader,
            desc=f"Baseline epoch {epoch}/{epochs}"
        ):
            batch = move_batch(batch, device)

            text_loss, image_loss = model(batch)

            total_loss = text_loss + image_loss

            optimizer.zero_grad()
            total_loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                gradient_clip
            )

            optimizer.step()

            text_sum += text_loss.item()
            image_sum += image_loss.item()
            batches += 1

        if batches == 0:
            raise RuntimeError(
                "Training loader is empty. "
                "Check your dataset and DataLoader."
            )

        validation_metrics = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            pad_id=pad_id
        )

        result = {
            "epoch": epoch,
            "train_text_loss": text_sum / batches,
            "train_image_loss": image_sum / batches,
            **validation_metrics,
            "seconds": time.time() - start_time
        }

        history.append(result)

        print(
            f"Epoch {epoch:2d}/{epochs} | "
            f"Train text {result['train_text_loss']:.3f} | "
            f"Train image {result['train_image_loss']:.3f} | "
            f"Val text {result['val_text_loss']:.3f} | "
            f"Perplexity {result['val_perplexity']:.1f} | "
            f"Cosine {result['val_image_cosine']:.3f} | "
            f"Recall@1 {result['recall@1']:.3f} "
            f"(copy-last {result['copy_last_recall@1']:.3f}) | "
            f"Recall@5 {result['recall@5']:.3f} "
            f"(copy-last {result['copy_last_recall@5']:.3f}) | "
            f"{result['seconds']:.0f}s"
        )

    return model, history

