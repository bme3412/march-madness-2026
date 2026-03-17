"""
Lightweight LSTM training for March Madness prediction.

Given data limitations (~2,500 tournament games), we use:
- Small architecture (hidden_dim=32, 1 layer)
- Aggressive regularization (dropout=0.5)
- Data augmentation (swap teams + flip label)
- Low ensemble weight (~10-15%)

The LSTM processes each team's game-by-game sequence to capture
late-season momentum and form.
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple
from pathlib import Path

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ─────────────────────────────────────────────────────────────
# LIGHTWEIGHT LSTM MODEL
# ─────────────────────────────────────────────────────────────

if HAS_TORCH:
    class LightweightMatchupLSTM(nn.Module):
        """Simplified LSTM for tournament prediction.

        Smaller than models.MatchupLSTM to prevent overfitting
        on limited tournament data (~2,500 games).
        """

        def __init__(
            self,
            input_dim: int = 8,
            hidden_dim: int = 32,
            dropout: float = 0.5,
        ):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=1,
                batch_first=True,
                dropout=0,  # No dropout for single layer
            )
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 2, 32),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(32, 1),
                nn.Sigmoid(),
            )

        def forward(self, seq_a: torch.Tensor, seq_b: torch.Tensor) -> torch.Tensor:
            """
            Args:
                seq_a: (batch, seq_len, input_dim) — Team A's game sequence
                seq_b: (batch, seq_len, input_dim) — Team B's game sequence

            Returns:
                (batch, 1) — P(A beats B)
            """
            _, (h_a, _) = self.lstm(seq_a)
            _, (h_b, _) = self.lstm(seq_b)

            # Use last layer hidden state
            emb_a = h_a[-1]
            emb_b = h_b[-1]

            combined = torch.cat([emb_a, emb_b], dim=1)
            return self.head(combined)


    class MatchupDataset(Dataset):
        """Dataset for tournament matchups with game sequences."""

        def __init__(
            self,
            sequences: dict,
            matchups: pd.DataFrame,
            augment: bool = True,
        ):
            """
            Args:
                sequences: Dict mapping (Season, TeamID) -> sequence array
                matchups: DataFrame with Season, TeamA, TeamB, Result columns
                augment: If True, double data by swapping teams
            """
            self.data = []

            for _, row in matchups.iterrows():
                season = row['Season']
                team_a, team_b = row['TeamA'], row['TeamB']
                result = row['Result']

                seq_a = sequences.get((season, team_a))
                seq_b = sequences.get((season, team_b))

                if seq_a is None or seq_b is None:
                    continue

                self.data.append((seq_a, seq_b, result))

                # Data augmentation: swap teams and flip label
                if augment:
                    self.data.append((seq_b, seq_a, 1 - result))

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            seq_a, seq_b, label = self.data[idx]
            return (
                torch.FloatTensor(seq_a),
                torch.FloatTensor(seq_b),
                torch.FloatTensor([label]),
            )


# ─────────────────────────────────────────────────────────────
# SEQUENCE BUILDING
# ─────────────────────────────────────────────────────────────

def build_game_sequences(
    detailed_results: pd.DataFrame,
    max_seq_len: int = 30,
) -> dict:
    """Build game-by-game feature sequences for all team-seasons.

    Returns dict mapping (Season, TeamID) -> array of shape (seq_len, n_features).
    """
    feature_cols = ['PointDiff', 'FGPct', 'FG3Pct', 'FTPct', 'Rebounds', 'Turnovers', 'Win', 'OT']

    sequences = {}

    # Process winning team records
    for _, row in detailed_results.iterrows():
        season = row['Season']

        # Winner record
        w_record = {
            'DayNum': row['DayNum'],
            'PointDiff': row['WScore'] - row['LScore'],
            'FGPct': row['WFGM'] / max(row['WFGA'], 1),
            'FG3Pct': row['WFGM3'] / max(row['WFGA3'], 1),
            'FTPct': row['WFTM'] / max(row['WFTA'], 1),
            'Rebounds': row['WOR'] + row['WDR'],
            'Turnovers': row['WTO'],
            'Win': 1,
            'OT': row['NumOT'],
        }

        # Loser record
        l_record = {
            'DayNum': row['DayNum'],
            'PointDiff': row['LScore'] - row['WScore'],
            'FGPct': row['LFGM'] / max(row['LFGA'], 1),
            'FG3Pct': row['LFGM3'] / max(row['LFGA3'], 1),
            'FTPct': row['LFTM'] / max(row['LFTA'], 1),
            'Rebounds': row['LOR'] + row['LDR'],
            'Turnovers': row['LTO'],
            'Win': 0,
            'OT': row['NumOT'],
        }

        for team_id, record in [(row['WTeamID'], w_record), (row['LTeamID'], l_record)]:
            key = (season, team_id)
            if key not in sequences:
                sequences[key] = []
            sequences[key].append(record)

    # Convert to arrays
    result = {}
    for key, games in sequences.items():
        # Sort by day
        games = sorted(games, key=lambda x: x['DayNum'])

        # Extract features
        feats = [[g[c] for c in feature_cols] for g in games]
        seq = np.array(feats)

        # Pad or truncate
        if len(seq) >= max_seq_len:
            seq = seq[-max_seq_len:]
        else:
            padding = np.zeros((max_seq_len - len(seq), len(feature_cols)))
            seq = np.vstack([padding, seq])

        result[key] = seq

    return result


# ─────────────────────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────────────────────

if HAS_TORCH:
    def train_lstm(
        sequences: dict,
        train_matchups: pd.DataFrame,
        val_matchups: Optional[pd.DataFrame] = None,
        input_dim: int = 8,
        hidden_dim: int = 32,
        dropout: float = 0.5,
        lr: float = 0.001,
        epochs: int = 50,
        batch_size: int = 32,
        patience: int = 5,
        device: str = "cpu",
    ) -> Tuple[nn.Module, dict]:
        """Train lightweight LSTM model.

        Args:
            sequences: Game sequences from build_game_sequences()
            train_matchups: Training tournament matchups
            val_matchups: Validation matchups (for early stopping)
            input_dim: Number of features per game
            hidden_dim: LSTM hidden dimension
            dropout: Dropout rate
            lr: Learning rate
            epochs: Max training epochs
            batch_size: Batch size
            patience: Early stopping patience
            device: "cpu" or "cuda"

        Returns:
            (trained_model, training_history)
        """
        print(f"  Training LSTM (hidden={hidden_dim}, dropout={dropout})...")

        # Create datasets
        train_dataset = MatchupDataset(sequences, train_matchups, augment=True)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        if val_matchups is not None:
            val_dataset = MatchupDataset(sequences, val_matchups, augment=False)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        else:
            val_loader = None

        print(f"  Train samples: {len(train_dataset)} (with augmentation)")
        if val_loader:
            print(f"  Val samples: {len(val_dataset)}")

        # Initialize model
        model = LightweightMatchupLSTM(input_dim, hidden_dim, dropout).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.BCELoss()

        history = {'train_loss': [], 'val_loss': [], 'val_brier': []}
        best_val_loss = float('inf')
        best_model_state = None
        patience_counter = 0

        for epoch in range(epochs):
            # Training
            model.train()
            train_loss = 0
            for seq_a, seq_b, labels in train_loader:
                seq_a, seq_b, labels = seq_a.to(device), seq_b.to(device), labels.to(device)

                optimizer.zero_grad()
                preds = model(seq_a, seq_b)
                loss = criterion(preds, labels)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()

            train_loss /= len(train_loader)
            history['train_loss'].append(train_loss)

            # Validation
            if val_loader:
                model.eval()
                val_loss = 0
                all_preds, all_labels = [], []

                with torch.no_grad():
                    for seq_a, seq_b, labels in val_loader:
                        seq_a, seq_b, labels = seq_a.to(device), seq_b.to(device), labels.to(device)
                        preds = model(seq_a, seq_b)
                        val_loss += criterion(preds, labels).item()
                        all_preds.extend(preds.cpu().numpy().flatten())
                        all_labels.extend(labels.cpu().numpy().flatten())

                val_loss /= len(val_loader)
                val_brier = np.mean((np.array(all_preds) - np.array(all_labels)) ** 2)

                history['val_loss'].append(val_loss)
                history['val_brier'].append(val_brier)

                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_model_state = model.state_dict().copy()
                    patience_counter = 0
                else:
                    patience_counter += 1

                if (epoch + 1) % 10 == 0:
                    print(f"    Epoch {epoch+1}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, val_brier={val_brier:.4f}")

                if patience_counter >= patience:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break
            else:
                if (epoch + 1) % 10 == 0:
                    print(f"    Epoch {epoch+1}: train_loss={train_loss:.4f}")

        # Restore best model
        if best_model_state is not None:
            model.load_state_dict(best_model_state)

        return model, history


    def predict_with_lstm(
        model: nn.Module,
        sequences: dict,
        matchups: pd.DataFrame,
        device: str = "cpu",
    ) -> np.ndarray:
        """Generate predictions for matchups using trained LSTM.

        Args:
            model: Trained LSTM model
            sequences: Game sequences
            matchups: DataFrame with Season, TeamA, TeamB columns

        Returns:
            Array of probabilities P(TeamA beats TeamB)
        """
        model.eval()
        predictions = []

        with torch.no_grad():
            for _, row in matchups.iterrows():
                season = row['Season']
                team_a, team_b = row['TeamA'], row['TeamB']

                seq_a = sequences.get((season, team_a))
                seq_b = sequences.get((season, team_b))

                if seq_a is None or seq_b is None:
                    predictions.append(0.5)  # Default to 50%
                    continue

                seq_a = torch.FloatTensor(seq_a).unsqueeze(0).to(device)
                seq_b = torch.FloatTensor(seq_b).unsqueeze(0).to(device)

                pred = model(seq_a, seq_b).cpu().numpy()[0, 0]
                predictions.append(pred)

        return np.array(predictions)


def save_lstm_model(model, filepath: str = "output/lstm_model.pt"):
    """Save trained LSTM model."""
    if not HAS_TORCH:
        return

    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), filepath)
    print(f"  💾 Saved LSTM model to {filepath}")


def load_lstm_model(
    filepath: str = "output/lstm_model.pt",
    input_dim: int = 8,
    hidden_dim: int = 32,
    dropout: float = 0.5,
):
    """Load saved LSTM model."""
    if not HAS_TORCH:
        raise ImportError("torch not installed")

    model = LightweightMatchupLSTM(input_dim, hidden_dim, dropout)
    model.load_state_dict(torch.load(filepath))
    model.eval()
    return model


if __name__ == "__main__":
    print("LSTM training module loaded.")
    print(f"PyTorch available: {HAS_TORCH}")
    if HAS_TORCH:
        print(f"CUDA available: {torch.cuda.is_available()}")
