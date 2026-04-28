import torch
import torch.optim as optim
import torch.nn as nn
import os
import json
from data_loader import get_data_loaders
from model import RemoteSensingModel

# 配置参数
DATA_DIR = r'D:\AAAlyk\experiment\高分辨率遥感图像地物分类\EuroSAT_RGB'
RESULT_DIR = r'D:\AAAlyk\experiment\高分辨率遥感图像地物分类\result'
BATCH_SIZE = 16
LR = 1e-4
EPOCHS = 15
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 确保结果目录存在
if not os.path.exists(RESULT_DIR):
    os.makedirs(RESULT_DIR)

def train():
    train_loader, val_loader, classes = get_data_loaders(DATA_DIR, BATCH_SIZE)
    model = RemoteSensingModel(num_classes=len(classes)).to(DEVICE)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    history = {'train_loss': [], 'val_acc': []}

    print(f"开始训练，设备: {DEVICE}")

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        
        # 验证阶段
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        acc = 100 * correct / total
        avg_loss = running_loss / len(train_loader)
        history['train_loss'].append(avg_loss)
        history['val_acc'].append(acc)
        
        print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {avg_loss:.4f} - Val Acc: {acc:.2f}%")

    # 保存最终模型到 result 文件夹
    model_path = os.path.join(RESULT_DIR, "remote_sensing_model.pth")
    torch.save(model.state_dict(), model_path)
    
    # 保存训练日志，方便写论文时画图
    with open(os.path.join(RESULT_DIR, 'train_log.json'), 'w') as f:
        json.dump(history, f)
        
    print(f"训练完成！模型和日志已保存至: {RESULT_DIR}")

if __name__ == "__main__":
    train()