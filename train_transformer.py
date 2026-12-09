"""OPTIONAL deep-learning angle: a tiny GPT-style transformer over SAN tokens.

Chess notation is a language, so we can train a small decoder-only
transformer (PyTorch) to model P(next SAN token | game so far, player).
Sequences are conditioned with two special tokens at the front:
``<player_name>`` and ``<white>``/``<black>`` (the colour that player has
in the game), followed by the game's SAN tokens.

This is deliberately TINY (default: 2 layers, d_model 64) so it trains on
the bundled sample corpus on CPU in a few minutes and proves the pipeline
end to end. It will not be a strong predictor at this size or on this
little data - that is stated honestly in the README. On the full corpus
(thousands of games) the same script scales up with the CLI size flags.

PyTorch is an OPTIONAL dependency (see requirements-optional.txt); this
module imports it lazily and exits with a clear message if it is missing.

Usage:
    python train_transformer.py [--epochs 5] [--out model/transformer.pt]
    python train_transformer.py --predict-checkpoint model/transformer.pt \
        --context "e4 e5 Nf3" --candidates "Nc6 Nf6 d6"
"""

from __future__ import annotations

import argparse
import os
import sys

from build_model import collect_corpus, iter_pgn_games
from predictor import player_color_in_game


def build_sequences(data_dir: str):
    """Return (sequences, vocab) where each sequence is a token list."""
    corpus = collect_corpus(data_dir)
    sequences = []
    vocab = {"<pad>", "<unk>"}
    for player, files in corpus.items():
        for path in files:
            for game in iter_pgn_games(path):
                color = player_color_in_game(game, player)
                if color is None:
                    continue
                import chess
                board = game.board()
                tokens = [f"<{player.lower()}>", "<white>" if color == chess.WHITE else "<black>"]
                vocab.update(tokens)
                node = game
                while node.variations:
                    node = node.variations[0]
                    san = board.san(node.move)
                    tokens.append(san)
                    vocab.add(san)
                    board.push(node.move)
                sequences.append(tokens)
    return sequences, sorted(vocab)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    here = os.path.dirname(__file__)
    ap.add_argument("--data", default=os.path.join(here, "data", "pgn"))
    ap.add_argument("--out", default=os.path.join(here, "model", "transformer.pt"))
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--predict-checkpoint", default=None)
    ap.add_argument("--context", default="")
    ap.add_argument("--candidates", default="")
    args = ap.parse_args(argv)

    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("PyTorch is not installed - it is OPTIONAL. Install with:")
        print("  pip install -r requirements-optional.txt")
        print("Everything else in this project works without it.")
        return 1

    class TinyGPT(nn.Module):
        def __init__(self, vocab_size, d_model=64, layers=2, heads=4, max_len=512):
            super().__init__()
            self.tok = nn.Embedding(vocab_size, d_model)
            self.pos = nn.Embedding(max_len, d_model)
            layer = nn.TransformerEncoderLayer(d_model, heads, d_model * 4, batch_first=True)
            self.tr = nn.TransformerEncoder(layer, layers)
            self.head = nn.Linear(d_model, vocab_size)

        def forward(self, idx):
            pos = torch.arange(idx.size(1), device=idx.device).unsqueeze(0)
            mask = torch.triu(torch.ones(idx.size(1), idx.size(1), device=idx.device) * float("-inf"), diagonal=1)
            h = self.tr(self.tok(idx) + self.pos(pos), mask=mask)
            return self.head(h)

    if args.predict_checkpoint:
        ckpt = torch.load(args.predict_checkpoint, map_location="cpu", weights_only=False)
        stoi, itos = ckpt["stoi"], ckpt["itos"]
        model = TinyGPT(len(itos), ckpt["d_model"], ckpt["layers"], ckpt["heads"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        ctx = [t for t in args.context.split() if t]
        ids = torch.tensor([[stoi.get(t, stoi["<unk>"]) for t in ctx]], dtype=torch.long)
        with torch.no_grad():
            probs = torch.softmax(model(ids)[0, -1], dim=-1)
        for cand in args.candidates.split():
            print(f"{cand}: {probs[stoi.get(cand, stoi['<unk>'])].item():.4f}")
        return 0

    sequences, vocab = build_sequences(args.data)
    if not sequences:
        print("No sequences built - corpus is empty.")
        return 1
    stoi = {t: i for i, t in enumerate(vocab)}
    itos = vocab
    data = [torch.tensor([stoi[t] for t in seq], dtype=torch.long) for seq in sequences]
    model = TinyGPT(len(vocab), args.d_model, args.layers, args.heads)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    loss_fn = nn.CrossEntropyLoss()
    print(f"Training TinyGPT: {len(sequences)} games, vocab {len(vocab)}, params {sum(p.numel() for p in model.parameters()):,}")
    for epoch in range(args.epochs):
        total_loss, steps = 0.0, 0
        for seq in data:
            if len(seq) < 3:
                continue
            x, y = seq[:-1].unsqueeze(0), seq[1:].unsqueeze(0)
            opt.zero_grad()
            loss = loss_fn(model(x).view(-1, len(vocab)), y.view(-1))
            loss.backward()
            opt.step()
            total_loss += loss.item()
            steps += 1
        print(f"  epoch {epoch + 1}/{args.epochs} loss {total_loss / max(steps,1):.4f}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(), "stoi": stoi, "itos": itos,
        "d_model": args.d_model, "layers": args.layers, "heads": args.heads,
    }, args.out)
    print(f"Checkpoint saved to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
