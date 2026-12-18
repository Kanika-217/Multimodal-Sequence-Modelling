
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_TOKENS = 256
PAD = 0
START = 1
END = 2


class NextFrameGRU(nn.Module):

    def __init__(self, vocab, d=384, d_img=768, d_row=1024, d_z=1024):
        super().__init__()

        self.image_proj = nn.Sequential(
            nn.Linear(d_img, d),
            nn.LayerNorm(d)
        )

        self.rows_proj = nn.Sequential(
            nn.Linear(d_row, d),
            nn.LayerNorm(d)
        )

        self.seg_proj = nn.Sequential(
            nn.Linear(d, d),
            nn.LayerNorm(d)
        )

        self.fuse_out = nn.Linear(3 * d, d)
        self.encoder = nn.GRU(d, d, batch_first=True)

        self.image_head = nn.Sequential(
            nn.Linear(d, d),
            nn.ReLU(),
            nn.Linear(d, d_z)
        )

        self.embedding = nn.Embedding(
            vocab,
            d,
            padding_idx=PAD
        )

        self.decoder_init = nn.Linear(d, d)
        self.decoder = nn.GRU(d, d, batch_first=True)
        self.text_out = nn.Linear(d, vocab)

    def segment_vector(self, tokens):
        keep = (tokens != PAD).unsqueeze(-1).float()

        return (
            (self.embedding(tokens) * keep).sum(2)
            / keep.sum(2).clamp(min=1)
        )

    def fuse(self, img, rows, seg):
        x = torch.cat(
            [
                self.image_proj(img),
                self.rows_proj(rows),
                self.seg_proj(seg)
            ],
            dim=-1
        )

        return self.fuse_out(x)

    def encode(self, img, rows, tokens):
        x = self.fuse(
            img,
            rows,
            self.segment_vector(tokens)
        )

        h, _ = self.encoder(x)
        return h

    def text_head(self, h, tokens):
        B, T, L = tokens.shape

        h0 = self.decoder_init(h).reshape(
            1, B * T, -1
        )

        inputs = self.embedding(
            tokens[..., :-1]
        ).reshape(
            B * T, L - 1, -1
        )

        out, _ = self.decoder(inputs, h0)

        return out.reshape(
            B, T, L - 1, -1
        )

    def text_loss(self, states, targets, reduction="mean"):
        real = targets != PAD

        return F.cross_entropy(
            self.text_out(states[real]),
            targets[real],
            reduction=reduction
        )

    def forward(self, batch):
        img, rows, z, tokens, mask = (
            batch[k]
            for k in (
                "img", "rows", "z",
                "tokens", "frame_mask"
            )
        )

        h = self.encode(
            img[:, :-1],
            rows[:, :-1],
            tokens[:, :-1]
        )

        has_next = mask[:, 1:]

        z_hat = self.image_head(h)

        image_loss = (
            1 - F.cosine_similarity(
                z_hat,
                z[:, 1:],
                dim=-1
            )
        )[has_next].mean()

        text_loss = self.text_loss(
            self.text_head(h, tokens[:, 1:]),
            tokens[:, 1:, 1:]
        )

        return text_loss, image_loss
