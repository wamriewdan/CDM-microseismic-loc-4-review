import torch.nn as nn

# --------------------------
# 2. 2D CNN Baseline
# --------------------------

class CNN2DRegressor(nn.Module):
    def __init__(self):
        super(CNN2DRegressor, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv5 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.conv6 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))
        self.pool2= nn.MaxPool2d(2)
        self.fc1  = nn.Linear(512 * 8 * 9, 64)
        self.fc2  = nn.Linear(64, 3)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))  # 620 -> 310
        x = self.pool(self.relu(self.conv2(x)))  # 310 -> 155
        x = self.pool(self.relu(self.conv3(x)))  # 155 -> 77
        x = self.pool2(self.relu(self.conv4(x)))  # 77  -> 38 
        x = self.pool2(self.relu(self.conv5(x)))  # 38  -> 19
        x = self.pool2(self.relu(self.conv6(x)))  # 19  -> 9

        x = x.view(-1, 512 * 8 * 9)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x
    