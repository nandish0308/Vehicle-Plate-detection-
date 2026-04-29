import torch
import torch.nn as nn

class CRNN(nn.Module):
    def __init__(self, num_classes, dropout=0.3):
        super().__init__()
        self.cnn = nn.Sequential(
            # Block 1 — [1,32,128] → [64,16,64]
            nn.Conv2d(1, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            # Block 2 — [64,16,64] → [128,8,32]
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            # Block 3 — H: 8→4, W stays 32
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(True),
            nn.MaxPool2d((2, 1)),
            # Block 4 — H: 4→2, W stays 32
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(True),
            nn.MaxPool2d((2, 1)),
            # Block 5 — H: 2→1, W stays 32
            nn.Conv2d(512, 512, kernel_size=(2, 1), padding=0),
            nn.BatchNorm2d(512), nn.ReLU(True),
        )
        self.dropout = nn.Dropout(dropout)
        self.lstm1   = nn.LSTM(512, 256, bidirectional=True, batch_first=True)
        self.proj    = nn.Linear(512, 256)
        self.lstm2   = nn.LSTM(256, 256, bidirectional=True, batch_first=True)
        self.fc      = nn.Linear(512, num_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        conv = self.cnn(x)                        # [B, 512, 1, 32]
        b, c, h, w = conv.size()
        assert h == 1, f"Expected height=1, got {h}. Architecture bug."
        conv = conv.squeeze(2).permute(0, 2, 1)   # [B, 32, 512]
        conv = self.dropout(conv)
        out, _ = self.lstm1(conv)                 # [B, 32, 512]
        out    = torch.relu(self.proj(out))        # [B, 32, 256]
        out    = self.dropout(out)
        out, _ = self.lstm2(out)                  # [B, 32, 512]
        out    = self.fc(out)                     # [B, 32, num_classes]
        return out.permute(1, 0, 2)               # [32, B, num_classes] for CTC (T, B, C)
