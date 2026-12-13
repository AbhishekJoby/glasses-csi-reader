import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiAntennaCNNEncoder(nn.Module):
    """
    Extracts spatial-frequency feature maps across WiFi antennas and subcarriers.
    """
    def __init__(self, in_channels=3, feature_dim=384):
        super(MultiAntennaCNNEncoder, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        
        # Pools across subcarrier axis while preserving temporal steps
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, None))
        self.projection = nn.Linear(256, feature_dim)

    def forward(self, x):
        # Input shape: (Batch, Antenna, Subcarriers, Time_Steps)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        
        # x shape: (Batch, 256, 1, Time_Steps)
        x = self.adaptive_pool(x).squeeze(2)  # Shape: (Batch, 256, Time_Steps)
        x = x.permute(0, 2, 1)                # Shape: (Batch, Time_Steps, 256)
        
        # Project to target feature embedding dimension
        out = self.projection(x)              # Shape: (Batch, Time_Steps, feature_dim)
        return out


class TedNetBiLSTMTransformer(nn.Module):
    """
    Sequential Hybrid WiFi Fall Detection Network:
    CNN (Spatial/Frequency) -> BiLSTM (Local Dynamics) -> Transformer (Global Attention) -> FC
    """
    def __init__(
        self, 
        in_channels=3,          # Number of receiver antennas
        cnn_feature_dim=384,    # CNN output embedding size
        lstm_hidden_dim=192,    # BiLSTM hidden size (192 * 2 = 384)
        num_lstm_layers=2,      # BiLSTM layer depth
        nhead=8,                # Transformer multi-head attention heads
        num_transformer_layers=2,# Transformer encoder layers
        num_classes=2,          # 2 classes: Fall vs. Non-Fall
        dropout=0.3
    ):
        super(TedNetBiLSTMTransformer, self).__init__()

        # 1. Spatial-Frequency Feature Extractor (CNN)
        self.cnn_encoder = MultiAntennaCNNEncoder(
            in_channels=in_channels, 
            feature_dim=cnn_feature_dim
        )

        # 2. Local Sequential Tracking (BiLSTM)
        self.bilstm = nn.LSTM(
            input_size=cnn_feature_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=num_lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_lstm_layers > 1 else 0.0
        )
        
        # Output of BiLSTM is hidden_dim * 2 (e.g., 192 * 2 = 384)
        bilstm_out_dim = lstm_hidden_dim * 2

        # Positional Encoding projection for Transformer
        self.pos_encoder = nn.Parameter(torch.randn(1, 500, bilstm_out_dim) * 0.02)

        # 3. Global Temporal Correlation (Transformer Encoder)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=bilstm_out_dim,
            nhead=nhead,
            dim_feedforward=bilstm_out_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=num_transformer_layers
        )

        # 4. Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(bilstm_out_dim, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # x shape: (Batch, Antenna, Subcarrier, Time_Steps)
        _, _, _, seq_len = x.shape

        # Step 1: CNN Spatial-Frequency Extraction
        # Output: (Batch, Time_Steps, 384)
        cnn_out = self.cnn_encoder(x)

        # Step 2: BiLSTM Recurrent Kinematics
        # Output: (Batch, Time_Steps, 384)
        lstm_out, _ = self.bilstm(cnn_out)

        # Step 3: Add Positional Embeddings & Pass to Transformer Encoder
        lstm_out = lstm_out + self.pos_encoder[:, :seq_len, :]
        # Output: (Batch, Time_Steps, 384)
        transformer_out = self.transformer_encoder(lstm_out)

        # Step 4: Temporal Global Average Pooling
        # Aggregates feature representations across all time steps
        context_vector = transformer_out.mean(dim=1)  # Output: (Batch, 384)

        # Step 5: Final Classification
        logits = self.classifier(context_vector)       # Output: (Batch, num_classes)
        return logits
