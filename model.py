import torch
import torch.nn as nn


class WasteSegregationModel(nn.Module):
    def __init__(self, num_classes=4):
        super(WasteSegregationModel, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 * 28 * 28, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
    


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def model_size(model):
    param_size = 0
    for param in model.parameters():
        param_size += param.numel() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.numel() * buffer.element_size()
    total_size = param_size + buffer_size
    return total_size / (1024 ** 2)  


model = WasteSegregationModel(num_classes=4)
x = torch.randn(32, 3, 224, 224)
output = model(x)
print(f"Output shape: {output.shape}")
print(f"Number of parameters: {count_parameters(model)}")
print(f"Model size: {model_size(model):.2f} MB")

"""
model = WasteSegregationModel(num_classes=4)
x = torch.randn(32, 3, 224, 224)
output = model(x)
print(f"Output shape: {output.shape}")
print(f"Number of parameters: {count_parameters(model)}")
print(f"Model size: {model_size(model):.2f} MB")
"""