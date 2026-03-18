import torch
from torch.utils.data import DataLoader, Dataset, Subset
import cv2
import numpy as np
import albumentations as A
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import KFold


class DCA1_Train_Dataset(Dataset):
    def __init__(self, data_dir, indices=None, transform=None):
        self.data_dir = data_dir
        self.indices = indices if indices is not None else range(1, 113)  # 1~112
        self.transform = transform
        
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        img_idx = self.indices[idx]
        image_path = os.path.join(self.data_dir, f"{img_idx}.pgm")
        mask_path = os.path.join(self.data_dir, f"{img_idx}_gt.pgm")
        
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        mask = mask / 255.0
        # numpy array를 torch tensor로 변환
        image = torch.from_numpy(image).float().unsqueeze(0)  # 채널 차원 추가 (1, H, W)
        mask = torch.from_numpy(mask).float().unsqueeze(0)
        
        return image, mask


class DCA1_Test_Dataset(Dataset):
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.indices = range(113, 135)  # 113~134
        
        # Test 데이터셋은 정규화만 적용
        self.transform = A.Compose([
            A.Normalize(mean=0, std=1)  # 정규화 (0~1)
        ], additional_targets={'mask': 'mask'})
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        img_idx = self.indices[idx]
        image_path = os.path.join(self.data_dir, f"{img_idx}.pgm")
        mask_path = os.path.join(self.data_dir, f"{img_idx}_gt.pgm")
        
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        # 정규화 적용
        normalized = self.transform(image=image, mask=mask)
        image = normalized['image']
        mask = mask / 255.0
        
        # numpy array를 torch tensor로 변환
        image = torch.from_numpy(image).float().unsqueeze(0)  # 채널 차원 추가 (1, H, W)
        mask = torch.from_numpy(mask).float().unsqueeze(0)
        
        return image, mask
    
def get_test_loader(data_dir, batch_size=4):
    test_dataset = DCA1_Test_Dataset(data_dir)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return test_loader
    
def get_kfold_loaders(data_dir, batch_size=4):
    # Transform 정의
    train_transform = A.Compose([
        A.Rotate(limit=30, p=0.5),
        A.Affine(translate_percent=0.1, scale=(0.8, 1.2), rotate=0, p=0.5),
        A.HorizontalFlip(p=0.5), # 좌우 반전 (혈관의 좌우 방향 다양성 추가)

        # 명암 및 대비 왜곡 (X-ray 촬영 환경/조영제 농도 모방)
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        # CLAHE(Contrast Limited Adaptive Histogram Equalization): 흐릿한 얇은 혈관의 윤곽을 강제로 뚜렷하게 만듦
        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.3),

        # 형태 왜곡 (구불구불한 혈관, 심장 박동에 의한 찌그러짐 모방)
        A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=0.4),
        A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.4),
        A.Normalize(mean=0, std=1)
    ], additional_targets={'mask': 'mask'})
    
    val_transform = A.Compose([
        A.Normalize(mean=0, std=1)
    ], additional_targets={'mask': 'mask'})
    
    # KFold 정의
    kf = KFold(n_splits=4, shuffle=False, random_state=None)
    all_indices = np.arange(1,113)
    
    loaders_list = []
    
    #kf.split <- train_indices, val_indices 쌍을 튜플로 반환 (n_splits만큼 나눔)
    for train_indices, val_indices in kf.split(all_indices):
        train_indices = all_indices[train_indices]
        val_indices = all_indices[val_indices]
        train_dataset = DCA1_Train_Dataset(data_dir, indices=train_indices, transform=train_transform)
        val_dataset = DCA1_Train_Dataset(data_dir, indices=val_indices, transform=val_transform)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        loaders_list.append((train_loader, val_loader))
        
    return loaders_list

class ARCADE_train_dataset(Dataset):
    def __init__(self, image_dir, mask_dir):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = A.Compose([
            A.Rotate(limit=30, p=0.5),
            A.Affine(translate_percent=0.1, scale=(0.8, 1.2), rotate=0, p=0.5),
            A.HorizontalFlip(p=0.5),
            A.Normalize(mean=0, std=1)  # 정규화 (0~1)
        ], additional_targets={'mask': 'mask'})
        self.image_filenames = sorted(os.listdir(image_dir))
    
    def __len__(self):
        return len(self.image_filenames)
    
    def __getitem__(self, idx):
        image_path = os.path.join(self.image_dir, self.image_filenames[idx])
        mask_path = os.path.join(self.mask_dir, self.image_filenames[idx])
        
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        
        # mask = mask / 255.0
        
        image_tensor = torch.from_numpy(image).float().unsqueeze(0)  # (1, H, W)
        mask_tensor = torch.from_numpy(mask).long().unsqueeze(0)    # (1, H, W)
        
        return image_tensor, mask_tensor
    
class ARCADE_val_dataset(Dataset):
    def __init__(self, image_dir, mask_dir):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = A.Compose([
            A.Normalize(mean=0, std=1)  # 정규화 (0~1)
        ], additional_targets={'mask': 'mask'})
        self.image_filenames = sorted(os.listdir(image_dir))
    
    def __len__(self):
        return len(self.image_filenames)
    
    def __getitem__(self, idx):
        image_path = os.path.join(self.image_dir, self.image_filenames[idx])
        mask_path = os.path.join(self.mask_dir, self.image_filenames[idx])
        
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        
        # mask = mask / 255.0
        
        image_tensor = torch.from_numpy(image).float().unsqueeze(0)  # (1, H, W)
        mask_tensor = torch.from_numpy(mask).long().unsqueeze(0)    # (1, H, W)
        
        return image_tensor, mask_tensor
    
class ARCADE_test_dataset(Dataset):
    def __init__(self, image_dir, mask_dir):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = A.Compose([
            A.Normalize(mean=0, std=1)  # 정규화 (0~1)
        ], additional_targets={'mask': 'mask'})
        self.image_filenames = sorted(os.listdir(image_dir))
    
    def __len__(self):
        return len(self.image_filenames)
    
    def __getitem__(self, idx):
        image_path = os.path.join(self.image_dir, self.image_filenames[idx])
        mask_path = os.path.join(self.mask_dir, self.image_filenames[idx])
        
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        
        # mask = mask / 255.0
        
        image_tensor = torch.from_numpy(image).float().unsqueeze(0)  # (1, H, W)
        mask_tensor = torch.from_numpy(mask).long().unsqueeze(0)    # (1, H, W)
        
        return image_tensor, mask_tensor
    
def get_ARCADE_loaders(train_image_dir, train_mask_dir, val_image_dir, val_mask_dir, test_image_dir, test_mask_dir, batch_size=8):
    train_dataset = ARCADE_train_dataset(train_image_dir, train_mask_dir)
    val_dataset = ARCADE_val_dataset(val_image_dir, val_mask_dir)
    test_dataset = ARCADE_test_dataset(test_image_dir, test_mask_dir)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader



# image_tensor, mask_tensor = DCA1_Test_Dataset('./data/DCA1/')[0]
# img_show = image_tensor.squeeze().numpy()
# mask_show = mask_tensor.squeeze().numpy()
# fig, axes = plt.subplots(1, 2, figsize=(10, 5), dpi = 200)
# axes[0].imshow(img_show, cmap='gray')
# axes[0].set_title(f'Image {img_show.shape}')

# axes[1].imshow(mask_show, cmap='gray')
# axes[1].set_title(f'Mask {mask_show.shape}')

# plt.savefig(f'./CAG_segmentation/raw_data.png', bbox_inches='tight')
# plt.close(fig)