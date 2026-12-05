"""Optional CPU-bounded GRU/BiLSTM/Transformer comparison on the same review splits."""
import argparse
import copy
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

from .training import metrics, split_rows


def tokenize(text):
    return re.findall(r'\w+|[^\w\s]', text.casefold())[:128]


class RecurrentClassifier(nn.Module):
    def __init__(self, vocabulary_size, labels, architecture):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, 64, padding_idx=0)
        self.bidirectional = architecture == 'bilstm'
        cls = nn.LSTM if self.bidirectional else nn.GRU
        self.rnn = cls(64, 64, batch_first=True, bidirectional=self.bidirectional)
        self.head = nn.Linear(128 if self.bidirectional else 64, labels)
        self.dropout = nn.Dropout(.2)

    def forward(self, tokens, lengths):
        emb = self.dropout(self.embedding(tokens))
        packed = nn.utils.rnn.pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.rnn(packed)
        if isinstance(hidden, tuple):
            hidden = hidden[0]
        features = torch.cat([hidden[-2], hidden[-1]], dim=1) if self.bidirectional else hidden[-1]
        return self.head(self.dropout(features))


class NeuralPredictor:
    def __init__(self, model, labels, vocab=None, tokenizer=None):
        self.model, self.classes_, self.vocab, self.tokenizer = model, np.array(labels), vocab, tokenizer

    def encode(self, texts):
        if self.tokenizer:
            return self.tokenizer(list(texts), padding=True, truncation=True, max_length=128, return_tensors='pt')
        tokens = [[self.vocab.get(w, 1) for w in tokenize(t)] or [1] for t in texts]
        lengths = torch.tensor([len(t) for t in tokens])
        padded = torch.zeros(len(tokens), int(lengths.max()), dtype=torch.long)
        for i, ids in enumerate(tokens):
            padded[i, :len(ids)] = torch.tensor(ids)
        return {'tokens': padded, 'lengths': lengths}

    def logits(self, texts):
        output = self.model(**self.encode(texts))
        return output.logits if self.tokenizer else output

    def predict(self, texts):
        self.model.eval()
        predicted = []
        with torch.inference_mode():
            for start in range(0, len(texts), 64):
                predicted.extend(self.logits(texts[start:start + 64]).argmax(1).cpu().tolist())
        return self.classes_[predicted]


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    np.random.seed(42)
    with (args.data / 'reviews.jsonl').open(encoding='utf-8') as f:
        splits = split_rows([json.loads(line) for line in f if line.strip()])
    labels = sorted({r['label'] for r in splits['train']})
    counts = Counter(r['label'] for r in splits['train'])
    weights = torch.tensor([len(splits['train']) / (len(labels) * counts[l]) for l in labels])
    for architecture in args.architectures:
        folder = args.models / ('benchmark-' + architecture + '-' + time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()))
        folder.mkdir(parents=True, exist_ok=False)
        tokenizer, vocab = None, None
        if architecture in ('gru', 'bilstm'):
            words = Counter(w for r in splits['train'] for w in tokenize(r['text']))
            vocab = {w: i + 2 for i, (w, _) in enumerate(words.most_common(30000))}
            model = RecurrentClassifier(len(vocab) + 2, len(labels), architecture)
        else:
            # Explicit opt-in downloads only; no remote repository code execution.
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            checkpoint = {'distilbert': 'distilbert/distilbert-base-multilingual-cased', 'xlm-roberta': 'FacebookAI/xlm-roberta-base'}[architecture]
            tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=False)
            model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=len(labels), trust_remote_code=False)
            model.gradient_checkpointing_enable()
        predictor = NeuralPredictor(model, labels, vocab, tokenizer)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5 if tokenizer else 1e-3)
        loss_fn = nn.CrossEntropyLoss(weight=weights)
        rows = splits['train']
        batches = DataLoader(list(range(len(rows))), batch_size=8 if tokenizer else 64, shuffle=True,
                             generator=torch.Generator().manual_seed(42))
        best_score, best_weights, best_epoch = -1, None, None
        start = time.perf_counter()
        for epoch in range(args.epochs):
            model.train()
            for indexes in batches:
                batch = [rows[i] for i in indexes.tolist()]
                optimizer.zero_grad(set_to_none=True)
                logits = predictor.logits([r['text'] for r in batch])
                y = torch.tensor([labels.index(r['label']) for r in batch])
                loss_fn(logits, y).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
            validation = metrics(predictor, splits['validation'])
            print(json.dumps({'architecture': architecture, 'epoch': epoch + 1, 'validation_macro_f1': validation['macro_f1']}), flush=True)
            if validation['macro_f1'] > best_score:
                best_score, best_epoch = validation['macro_f1'], epoch + 1
                best_weights = copy.deepcopy(model.state_dict())
        model.load_state_dict(best_weights)
        result = {'architecture': architecture, 'epochs': args.epochs, 'best_epoch': best_epoch,
                  'training_seconds': time.perf_counter() - start, 'validation': metrics(predictor, splits['validation']),
                  'test': metrics(predictor, splits['test']), 'split_counts': {k: len(v) for k, v in splits.items()},
                  'production_active': False, 'note': 'Benchmark only; compare validation quality and deployment memory before activation.'}
        if tokenizer:
            model.save_pretrained(folder)
            tokenizer.save_pretrained(folder)
        else:
            torch.save({'state_dict': best_weights, 'vocab': vocab, 'labels': labels, 'architecture': architecture}, folder / 'weights.pt')
        (folder / 'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps({'saved': str(folder), 'test_macro_f1': result['test']['macro_f1']}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--architectures', nargs='+', choices=['gru', 'bilstm', 'distilbert', 'xlm-roberta'], default=['gru', 'bilstm'])
    p.add_argument('--data', type=Path, default=Path('data/training'))
    p.add_argument('--models', type=Path, default=Path('models'))
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--threads', type=int, default=3)
    args = p.parse_args()
    if args.epochs < 1 or not 1 <= args.threads <= 5:
        p.error('Use positive epochs and 1–5 CPU threads')
    run(args)
