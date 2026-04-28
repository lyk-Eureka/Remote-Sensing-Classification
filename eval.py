import torch
import matplotlib.pyplot as plt
import os
from data_loader import get_data_loaders
from model import RemoteSensingModel

DATA_DIR = r'D:\AAAlyk\experiment\高分辨率遥感图像地物分类\EuroSAT_RGB'
RESULT_DIR = r'D:\AAAlyk\experiment\高分辨率遥感图像地物分类\result'
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def evaluate_and_plot():
    train_loader, val_loader, classes = get_data_loaders(DATA_DIR)
    
    # 加载模型
    model = RemoteSensingModel(num_classes=len(classes)).to(DEVICE)
    model_path = os.path.join(RESULT_DIR, "remote_sensing_model.pth")
    model.load_state_dict(torch.load(model_path))
    model.eval()

    inputs, labels = next(iter(val_loader))
    inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
    outputs = model(inputs)
    _, preds = torch.max(outputs, 1)

    # 绘制预测对比图
    plt.figure(figsize=(15, 10))
    for i in range(8): # 展示8张图
        plt.subplot(2, 4, i+1)
        img = inputs[i].cpu().numpy().transpose((1, 2, 0))
        img = img * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]
        plt.imshow(img.clip(0, 1))
        color = 'green' if preds[i] == labels[i] else 'red'
        plt.title(f"True: {classes[labels[i]]}\nPred: {classes[preds[i]]}", color=color)
        plt.axis('off')
    
    # 保存可视化结果
    save_path = os.path.join(RESULT_DIR, "prediction_visual.png")
    plt.savefig(save_path)
    print(f"可视化结果已保存至: {save_path}")
    plt.show()

if __name__ == "__main__":
    evaluate_and_plot()