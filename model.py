import torch.nn as nn
from torchvision import models
import ssl

# 修复 SSL 证书下载问题的全局设置
ssl._create_default_https_context = ssl._create_unverified_context

class RemoteSensingModel(nn.Module):
    def __init__(self, num_classes=10):
        super(RemoteSensingModel, self).__init__()
        # 如果依然报错，可以将 weights='DEFAULT' 改为 weights=None
        self.backbone = models.resnet50(weights='DEFAULT')
        
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)