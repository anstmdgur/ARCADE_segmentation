import torch
from torch import nn
import torchvision.models as models

class ResnetUnet(nn.Module):
    def __init__(self):
        super(ResnetUnet, self).__init__()
        
        resnet = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V1)

        self.enc0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu) # 64
        self.enc1 = nn.Sequential(resnet.maxpool, resnet.layer1)         # 256
        self.enc2 = resnet.layer2                                        # 512
        self.enc3 = resnet.layer3                                        # 1024
        self.enc4 = resnet.layer4                                        # 2048

        def conv_block(in_channels, out_channels):
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )

        
        self.dec4 = nn.ConvTranspose2d(2048, 1024, kernel_size=2, stride=2)
        self.dec4_conv1 = conv_block(1024 + 1024, 1024) # 2048 -> 1024
        self.dec4_conv2 = conv_block(1024, 1024)

        self.dec3 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec3_conv1 = conv_block(512 + 512, 512) # 1024 -> 512
        self.dec3_conv2 = conv_block(512, 512)

        self.dec2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec2_conv1 = conv_block(256 + 256, 256)    # 512 -> 256
        self.dec2_conv2 = conv_block(256, 256)

        self.dec1 = nn.ConvTranspose2d(256, 64, kernel_size=2, stride=2)
        self.dec1_conv1 = conv_block(64 + 64, 64)       # 128 -> 64
        self.dec1_conv2 = conv_block(64, 64)
        
        
        self.final_upconv = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.final_conv1 = conv_block(32, 32)
        self.final_conv2 = conv_block(32, 32)
        self.final = nn.Conv2d(32, 27, kernel_size=1, stride=1)

        self.dropout = nn.Dropout2d(p=0.4)


    def forward(self, x):
        # x = nn.functional.pad(x, (10,10,10,10), mode='reflect')
        
        enc0 = self.enc0(x)
        enc1 = self.enc1(enc0)
        enc2 = self.enc2(enc1)
        enc3 = self.enc3(enc2)
        enc4 = self.enc4(enc3)

        # enc4 = self.dropout(enc4)
        
        dec4 = self.dec4(enc4)
        dec4 = torch.cat((dec4, enc3), dim=1)
        dec4 = self.dec4_conv1(dec4)
        dec4 = self.dec4_conv2(dec4)

        dec3 = self.dec3(dec4)
        dec3 = torch.cat((dec3, enc2), dim=1)
        dec3 = self.dec3_conv1(dec3)
        dec3 = self.dec3_conv2(dec3)

        dec2 = self.dec2(dec3)
        dec2 = torch.cat((dec2, enc1), dim=1)
        dec2 = self.dec2_conv1(dec2)
        dec2 = self.dec2_conv2(dec2)

        dec1 = self.dec1(dec2)
        dec1 = torch.cat((dec1, enc0), dim=1)
        dec1 = self.dec1_conv1(dec1)
        dec1 = self.dec1_conv2(dec1)

        out = self.final_upconv(dec1)
        out = self.final_conv1(out)
        out = self.final_conv2(out)

        # out = out[:, :, 10:-10, 10:-10]

        out = self.final(out)
        return out
    


