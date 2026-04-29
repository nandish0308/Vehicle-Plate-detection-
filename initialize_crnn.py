import torch
import torch.nn as nn

class CRNN(nn.Module):
    def __init__(self, num_classes):
        super(CRNN, self).__init__()
        
        # --- 1. CONVOLUTIONAL LAYERS (Vision) ---
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.ReLU(True), nn.MaxPool2d((2, 2), (2, 1), (0, 1)),
            nn.Conv2d(256, 512, kernel_size=3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1), nn.ReLU(True), nn.MaxPool2d((2, 2), (2, 1), (0, 1)),
            nn.Conv2d(512, 512, kernel_size=2, padding=0), nn.BatchNorm2d(512), nn.ReLU(True)
        )
        
        # --- 2. RECURRENT LAYERS (Left-to-Right scanning context) ---
        self.rnn = nn.Sequential(
            nn.LSTM(512, 256, bidirectional=True, batch_first=True),
        )
        self.linear1 = nn.Linear(512, 256)
        self.lstm2 = nn.LSTM(256, 256, bidirectional=True, batch_first=True)
        
        # --- 3. CLASSIFICATION LAYER ---
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        # x input is [Batch, 1(Grayscale), 32(Height), 128(Width)]
        conv = self.cnn(x)
        
        # Reshape to [Batch, Width, Channels] for the sequence RNN
        b, c, h, w = conv.size()
        conv = conv.squeeze(2) # Strip the height dimension
        conv = conv.permute(0, 2, 1) 
        
        # Pass features through the recurrent logic
        rnn_out, _ = self.rnn[0](conv)
        rnn_out = self.linear1(rnn_out)
        rnn_out, _ = self.lstm2(rnn_out)
        
        # Map to our character dictionary limits (A-Z, 0-9)
        output = self.fc(rnn_out)
        
        # Returns [Time_steps/Width, Batch, Classes] -> Required specifically for PyTorch CTC Loss
        return output.permute(1, 0, 2)
        
print("✅ Industrial CRNN Architecture Initialized!")
