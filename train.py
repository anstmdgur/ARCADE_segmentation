import torch
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn

#smooth = 0으로 나누기 방지 + 객체 크기가 매우 작을때 loss가 너무 크게 증가하는 경우를 방지
def dice_loss(pred, target, smooth=1):
    pred = torch.sigmoid(pred)
    
    pred_flat = pred.view(pred.size(0), -1)
    target_flat = target.view(target.size(0), -1).float()

    intersection = (pred_flat * target_flat).sum(1)
    union = pred_flat.sum(1) + target_flat.sum(1)
    
    # 배치별로 Dice 계수를 구한 뒤 평균 계산
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return 1 - dice.mean()

def iou_score(pred, target, threshold=0.5, smooth=1):
    pred_prob = torch.sigmoid(pred)
    pred_bin = (pred_prob > threshold).float()

    # 배치 단위로 평탄화하여 계산
    pred_flat = pred_bin.view(pred_bin.size(0), -1) #0번 dimension은 놔두고 나머지를 flatten
    target_flat = target.view(target.size(0), -1).float()

    intersection = (pred_flat * target_flat).sum(1)
    union = pred_flat.sum(1) + target_flat.sum(1) - intersection

    iou = (intersection + smooth) / (union + smooth)
    return iou.mean() #batch당 평균

def model_train(dataloader, model, optimizer, device):
    model.train()
    iou_sum = 0
    train_loss_sum = 0
    bce_loss = nn.BCEWithLogitsLoss()

    for image, label in dataloader:
        optimizer.zero_grad()

        x_train = image.to(device)
        y_train = label.to(device)
        x_train = x_train.repeat(1, 3, 1, 1)

        output = model(x_train)
        loss = 0.2 * bce_loss(output, y_train) + 0.8 * dice_loss(output, y_train)
        train_loss_sum += loss.item()

        iou = iou_score(output, y_train)
        iou_sum += iou.item()

        

        loss.backward() #기울기 누적
        optimizer.step()
        optimizer.zero_grad()  # 기울기 초기화


    avg_loss = train_loss_sum / len(dataloader)
    avg_iou = iou_sum / len(dataloader)

    return avg_loss, avg_iou

def model_evaluate(dataloader, model, device,mode = 'validation'):
    model.eval()
    iou_sum = 0
    eval_loss_sum = 0
    bce_loss = nn.BCEWithLogitsLoss()
    if mode == 'test':
        test_predictions = []
        test_labels = []
        test_images = []
    with torch.no_grad():
        for image, label in dataloader:

            x_train = image.to(device)
            y_train = label.to(device)
            x_train = x_train.repeat(1, 3, 1, 1)

            output = model(x_train)
            loss = 0.2 * bce_loss(output, y_train) + 0.8 * dice_loss(output, y_train)
            eval_loss_sum += loss.item()

            iou = iou_score(output, y_train)
            iou_sum += iou.item()
            if mode == 'test':
                output = torch.sigmoid(output)
                output = (output > 0.5).float()
                test_predictions.extend(output.cpu().numpy())
                test_labels.extend(y_train.cpu().numpy())
                test_images.extend(x_train.cpu().numpy())

    if mode == 'test':
        i=1
        for pred, label, image in zip(test_predictions, test_labels, test_images):
            pred = pred.squeeze()
            label = label.squeeze()
            image = image[0]
            fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi = 200)
            axes[0].imshow(image, cmap='gray', vmin=0, vmax=1)
            axes[0].set_title(f'Image {image.shape}')

            axes[1].imshow(pred, cmap='gray', vmin=0, vmax=1)
            axes[1].set_title(f'Mask {pred.shape}')

            axes[2].imshow(label, cmap='gray', vmin=0, vmax=1)
            axes[2].set_title(f'Ground Truth {label.shape}')

            plt.savefig(f'./CAG_segmentation/ARCADE_test_result/test_result_{i}.png', bbox_inches='tight')
            plt.close(fig)
            i+=1

        test_labels = np.array(test_labels).flatten()
        test_predictions = np.array(test_predictions).flatten()
        report = classification_report(test_labels, test_predictions, digits=4)
        with open(f"./CAG_segmentation/result_ARCADE.txt", "a", encoding="utf-8") as f:
            f.write(report)
    avg_loss = eval_loss_sum / len(dataloader)
    avg_iou = iou_sum / len(dataloader)

    return avg_loss, avg_iou


class EarlyStopping():
    def __init__(self,patience = 10, delta = 0.0005,verbose = True):
        self.patience = patience 
        self.delta = delta 
        self.verbose = verbose 

        self.count = 0
        self.best_score = None
        self.early_stop = False 
        self.val_loss_min = float('inf')

    def save_checkpoint(self, val_loss, model):
        if self.verbose :
            print(f"Validation loss decreased to {val_loss}. save model\n")
            path = f'./CAG_segmentation/checkpoint.pt'
            torch.save(model.state_dict(),path)
            self.val_loss_min = val_loss

    def __call__(self, val_loss, model):
        score = -val_loss
        
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss,model)
            return 1
        elif score < self.best_score + self.delta: 
            self.count += 1
            if self.verbose:
                print(f"EarlyStopping count: {self.count}\n")
            if self.count >= self.patience:
                self.early_stop = True
                return 0
        else: 
            self.best_score = score
            self.save_checkpoint(val_loss,model)
            self.count = 0
            return 1