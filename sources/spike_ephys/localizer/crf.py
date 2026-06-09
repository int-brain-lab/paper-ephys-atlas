"""
Linear-chain CRF for sequence labeling on probe channels.

Sits on top of a frozen per-channel classifier: the classifier provides
emission scores (logits) and the CRF adds learnable transition scores
to enforce spatial coherence along the probe.

BiLSTMCRF adds a bidirectional LSTM between the classifier and CRF,
so each channel's emission is informed by both upper and lower neighbors.
"""
import torch
import torch.nn as nn


class LinearChainCRF(nn.Module):
    """Linear-chain Conditional Random Field.

    Parameters:
        n_classes: number of label classes
        init_transitions: optional (C, C) tensor for initializing transition scores
        init_start: optional (C,) tensor for initializing start transition scores
        init_end: optional (C,) tensor for initializing end transition scores
        transition_mask: optional (C, C) bool tensor — True = allowed, False = forbidden.
            Forbidden transitions get -10000 added so Viterbi/forward never use them.
            Same for start_mask (C,) and end_mask (C,).

    Learnable parameters:
        transitions: (C, C) transition[i, j] = score for label i -> label j
        start_transitions: (C,) score for starting with each label
        end_transitions: (C,) score for ending with each label
    """

    NEG_INF = -10000.0

    def __init__(self, n_classes, init_transitions=None, init_start=None,
                 init_end=None, transition_mask=None, start_mask=None,
                 end_mask=None):
        super().__init__()
        self.n_classes = n_classes

        # Initialize transitions
        if init_transitions is not None:
            self.transitions = nn.Parameter(init_transitions.clone())
        else:
            self.transitions = nn.Parameter(torch.zeros(n_classes, n_classes))
            nn.init.uniform_(self.transitions, -0.1, 0.1)

        if init_start is not None:
            self.start_transitions = nn.Parameter(init_start.clone())
        else:
            self.start_transitions = nn.Parameter(torch.zeros(n_classes))
            nn.init.uniform_(self.start_transitions, -0.1, 0.1)

        if init_end is not None:
            self.end_transitions = nn.Parameter(init_end.clone())
        else:
            self.end_transitions = nn.Parameter(torch.zeros(n_classes))
            nn.init.uniform_(self.end_transitions, -0.1, 0.1)

        # Register masks as buffers (non-learnable, move with .to(device))
        if transition_mask is not None:
            self.register_buffer("transition_mask", transition_mask.bool())
        else:
            self.register_buffer("transition_mask", None)

        if start_mask is not None:
            self.register_buffer("start_mask", start_mask.bool())
        else:
            self.register_buffer("start_mask", None)

        if end_mask is not None:
            self.register_buffer("end_mask", end_mask.bool())
        else:
            self.register_buffer("end_mask", None)

    def _get_transitions(self):
        """Return transitions with forbidden entries masked to -inf."""
        t = self.transitions
        if self.transition_mask is not None:
            t = t.masked_fill(~self.transition_mask, self.NEG_INF)
        return t

    def _get_start_transitions(self):
        s = self.start_transitions
        if self.start_mask is not None:
            s = s.masked_fill(~self.start_mask, self.NEG_INF)
        return s

    def _get_end_transitions(self):
        e = self.end_transitions
        if self.end_mask is not None:
            e = e.masked_fill(~self.end_mask, self.NEG_INF)
        return e

    def forward(self, emissions, labels):
        """Compute CRF negative log-likelihood.

        Args:
            emissions: (T, C) logits from classifier for one probe
            labels: (T,) integer labels

        Returns:
            nll: scalar negative log-likelihood loss
        """
        gold_score = self._score_sequence(emissions, labels)
        log_Z = self._forward_algorithm(emissions)
        return log_Z - gold_score

    def _score_sequence(self, emissions, labels):
        """Score of the gold label sequence."""
        T = emissions.shape[0]
        trans = self._get_transitions()
        start_t = self._get_start_transitions()
        end_t = self._get_end_transitions()

        score = start_t[labels[0]] + emissions[0, labels[0]]
        for t in range(1, T):
            score = score + trans[labels[t - 1], labels[t]]
            score = score + emissions[t, labels[t]]
        score = score + end_t[labels[T - 1]]
        return score

    def _forward_algorithm(self, emissions):
        """Compute log partition function via forward algorithm."""
        T, C = emissions.shape
        trans = self._get_transitions()
        start_t = self._get_start_transitions()
        end_t = self._get_end_transitions()

        alpha = start_t + emissions[0]
        for t in range(1, T):
            alpha = torch.logsumexp(
                alpha.unsqueeze(1) + trans, dim=0
            ) + emissions[t]

        log_Z = torch.logsumexp(alpha + end_t, dim=0)
        return log_Z

    @torch.no_grad()
    def viterbi_decode(self, emissions):
        """Find the best label sequence via Viterbi algorithm."""
        T, C = emissions.shape
        trans = self._get_transitions()
        start_t = self._get_start_transitions()
        end_t = self._get_end_transitions()

        viterbi = start_t + emissions[0]
        backpointers = []
        for t in range(1, T):
            scores = viterbi.unsqueeze(1) + trans
            best_scores, best_prev = scores.max(dim=0)
            viterbi = best_scores + emissions[t]
            backpointers.append(best_prev)

        viterbi = viterbi + end_t
        best_last = viterbi.argmax()

        best_path = [best_last.item()]
        for bp in reversed(backpointers):
            best_path.append(bp[best_path[-1]].item())
        best_path.reverse()

        return torch.tensor(best_path, dtype=torch.long, device=emissions.device)


class BiLSTMCRF(nn.Module):
    """BiLSTM + CRF: bidirectional context-aware emissions + transition constraints.

    The BiLSTM refines per-channel logits using context from both directions
    (upper and lower neighbors), then the CRF enforces valid region transitions.

    Parameters:
        n_classes: number of label classes
        lstm_hidden: hidden size of each LSTM direction (total = 2 * lstm_hidden)
        n_lstm_layers: number of stacked LSTM layers
        dropout: dropout between LSTM layers (only if n_lstm_layers > 1)
    """

    def __init__(self, n_classes, lstm_hidden=64, n_lstm_layers=1, dropout=0.0,
                 init_transitions=None, init_start=None, init_end=None,
                 transition_mask=None, start_mask=None, end_mask=None):
        super().__init__()
        self.n_classes = n_classes
        self.lstm = nn.LSTM(
            input_size=n_classes,
            hidden_size=lstm_hidden,
            num_layers=n_lstm_layers,
            bidirectional=True,
            batch_first=False,
            dropout=dropout if n_lstm_layers > 1 else 0.0,
        )
        # Project BiLSTM output back to n_classes for CRF emissions
        self.projection = nn.Linear(2 * lstm_hidden, n_classes)
        self.crf = LinearChainCRF(
            n_classes, init_transitions=init_transitions,
            init_start=init_start, init_end=init_end,
            transition_mask=transition_mask, start_mask=start_mask,
            end_mask=end_mask,
        )

    def forward(self, emissions, labels):
        """Compute BiLSTM-CRF negative log-likelihood.

        Args:
            emissions: (T, C) raw logits from frozen classifier
            labels: (T,) integer labels

        Returns:
            nll: scalar negative log-likelihood loss
        """
        refined = self._refine_emissions(emissions)
        return self.crf(refined, labels)

    def _refine_emissions(self, emissions):
        """Pass logits through BiLSTM + projection."""
        # LSTM expects (T, batch, features) — add batch dim
        x = emissions.unsqueeze(1)  # (T, 1, C)
        lstm_out, _ = self.lstm(x)  # (T, 1, 2*hidden)
        lstm_out = lstm_out.squeeze(1)  # (T, 2*hidden)
        refined = self.projection(lstm_out)  # (T, C)
        # Add residual connection: refined emissions = LSTM output + original logits
        return refined + emissions

    @torch.no_grad()
    def viterbi_decode(self, emissions):
        """Viterbi decode with BiLSTM-refined emissions."""
        refined = self._refine_emissions(emissions)
        return self.crf.viterbi_decode(refined)
