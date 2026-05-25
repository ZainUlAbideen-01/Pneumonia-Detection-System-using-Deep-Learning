import torch
import torch.nn as nn
import torchvision.models as models

# Deep Learning Model (Transfer Learning: ResNet18)
# Binary classification: NORMAL vs PNEUMONIA

class PneumoniaNet(nn.Module):
    def __init__(self, num_classes=2):
        super(PneumoniaNet, self).__init__()

        self.model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        # Replace the final fully connected layer
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)


if __name__ == "__main__":
    model = PneumoniaNet()
    x = torch.randn(1, 3, 224, 224)
    out = model(x)
    print("Output shape:", out.shape)