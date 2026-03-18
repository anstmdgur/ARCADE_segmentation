import dataset
import model
import train
import torch
import torch.optim
import matplotlib.pyplot as plt


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


EPOCHS = 400

early_stopping = train.EarlyStopping(patience = 30)
train_loss_history = []
val_loss_history = []

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
mymodel = model.ResnetUnet().to(device)
mymodel.load_state_dict(torch.load('./CAG_segmentation/checkpoint_multiclass.pt'))
optimizer = torch.optim.AdamW(mymodel.parameters(), lr=1e-3,betas=(0.9, 0.999), weight_decay=1e-6)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode = 'min', factor = 0.4, patience = 5, min_lr = 1e-6)
class_weights = train.build_class_weights_from_masks(
    mask_dir='./data/ARCADE/syntax/train/multi/',
    num_classes=27,
    device=device
)
train_loader, validation_loader, test_loader = dataset.get_ARCADE_loaders(
    train_image_dir="./data/ARCADE/syntax/train/images/",
    train_mask_dir="./data/ARCADE/syntax/train/multi/",
    val_image_dir="./data/ARCADE/syntax/val/images/",
    val_mask_dir="./data/ARCADE/syntax/val/multi/",
    test_image_dir="./data/ARCADE/syntax/test/images/",
    test_mask_dir="./data/ARCADE/syntax/test/multi/",   
    batch_size=8
)
# for epoch in range(EPOCHS):
#     train_loss, train_iou = train.model_train(train_loader, mymodel, optimizer, device, class_weights=class_weights)
#     val_loss, val_iou = train.model_evaluate(validation_loader, mymodel, device, class_weights=class_weights)
#     scheduler.step(val_loss)

#     print(f"Epoch {epoch+1}/{EPOCHS}, Train Loss: {train_loss:.4f}, Train IoU: {train_iou:.4f}, Val Loss: {val_loss:.4f}, Val IoU: {val_iou:.4f}")

#     train_loss_history.append(train_loss)
#     val_loss_history.append(val_loss)

#     if early_stopping(val_loss, mymodel):
#         with open(f"./CAG_segmentation/result_ARCADE_multiclass.txt", "w", encoding="utf-8") as f:
#             f.write(f"Epoch {epoch+1}/{EPOCHS}, Train Loss: {train_loss:.4f}, Train IoU: {train_iou:.4f}, Val Loss: {val_loss:.4f}, Val IoU: {val_iou:.4f}\n")
#     if early_stopping.early_stop:
#         print("Early stopping triggered")
#         last_epoch = epoch + 1 
#         with open(f"./CAG_segmentation/result_ARCADE_multiclass.txt", "a", encoding="utf-8") as f:
#             f.write(f"Last epoch: {last_epoch}\n")
#             f.write(f"Early stopping patience: {early_stopping.patience}\n")
#         epochs = range(1,last_epoch+1)
#         plt.figure(figsize=(12, 8),dpi= 300)
#         plt.plot(epochs, train_loss_history,'b-',label = 'Training Loss')
#         plt.plot(epochs, val_loss_history,'r-',label = 'Validation Loss')
#         plt.title('Loss History')
#         plt.xlabel('Epochs')
#         plt.ylabel('Loss')
#         plt.legend()

#         plt.tight_layout()
#         plt.savefig(f"./CAG_segmentation/ARCADE_loss_history.png", dpi=300)
#         break


mymodel = model.ResnetUnet().to(device)
mymodel.load_state_dict(torch.load('./CAG_segmentation/checkpoint_multiclass.pt'))
test_loss, test_iou = train.model_evaluate(test_loader, mymodel,device, mode='test')
with open(f"./CAG_segmentation/result_ARCADE_multiclass.txt", "a", encoding="utf-8") as f:
    f.write(f"\nTest Loss: {test_loss:.4f}, Test IoU: {test_iou:.4f}\n")