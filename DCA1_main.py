import dataset
import model
import train
import torch
import torch.optim
import matplotlib.pyplot as plt


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


EPOCHS = 400

early_stopping = train.EarlyStopping(patience = 50)
train_loss_history = []
val_loss_history = []
for fold, (train_loader, validation_loader) in enumerate(dataset.get_kfold_loaders(data_dir="./data/DCA1/", batch_size=4)):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mymodel = model.ResnetUnet().to(device)
    optimizer = torch.optim.AdamW(mymodel.parameters(), lr=1e-3,betas=(0.9, 0.999), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode = 'min', factor = 0.5, patience = 20, min_lr = 1e-5)
    for epoch in range(EPOCHS):
        train_loss, train_iou = train.model_train(train_loader, mymodel, optimizer, device)
        val_loss, val_iou = train.model_evaluate(validation_loader, mymodel,device)
        scheduler.step(val_loss)

        print(f"Epoch {epoch+1}/{EPOCHS}, Train Loss: {train_loss:.4f}, Train IoU: {train_iou:.4f}, Val Loss: {val_loss:.4f}, Val IoU: {val_iou:.4f}")

        train_loss_history.append(train_loss)
        val_loss_history.append(val_loss)

        if early_stopping(val_loss, mymodel):
            with open(f"./CAG_segmentation/result_fold_{fold}.txt", "w", encoding="utf-8") as f:
                f.write(f"Epoch {epoch+1}/{EPOCHS}, Train Loss: {train_loss:.4f}, Train IoU: {train_iou:.4f}, Val Loss: {val_loss:.4f}, Val IoU: {val_iou:.4f}\n")
        if early_stopping.early_stop:
            print("Early stopping triggered")
            last_epoch = epoch + 1 
            with open(f"./CAG_segmentation/result_fold_{fold}.txt", "a", encoding="utf-8") as f:
                f.write(f"Last epoch: {last_epoch}\n")
                f.write(f"Early stopping patience: {early_stopping.patience}\n")
            epochs = range(1,last_epoch+1)
            plt.figure(figsize=(12, 8),dpi= 300)
            plt.plot(epochs, train_loss_history,'b-',label = 'Training Loss')
            plt.plot(epochs, val_loss_history,'r-',label = 'Validation Loss')
            plt.title('Loss History')
            plt.xlabel('Epochs')
            plt.ylabel('Loss')
            plt.legend()

            plt.tight_layout()
            plt.savefig(f"./CAG_segmentation/loss_history_fold_{fold}.png", dpi=300)
            break
    break

test_loader = dataset.get_test_loader(data_dir="./data/DCA1/", batch_size=4)
mymodel = model.ResnetUnet().to(device)
mymodel.load_state_dict(torch.load('./CAG_segmentation/checkpoint.pt'))
test_loss, test_iou = train.model_evaluate(test_loader, mymodel,device, mode='test')
with open(f"./CAG_segmentation/result_test.txt", "a", encoding="utf-8") as f:
    f.write(f"Test Loss: {test_loss:.4f}, Test IoU: {test_iou:.4f}\n")
