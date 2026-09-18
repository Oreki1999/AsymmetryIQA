# DISTS-style perceptual losses adapted for the paper's feature backbones.
# DISTS: Copyright (c) 2020 Keyan Ding; see licenses/LICENSE_DISTS.
import numpy as np
import torch
from torchvision import models
import torch.nn as nn
import torch.nn.functional as F

from basicsr.utils.registry import LOSS_REGISTRY
from basicsr.clip.mod_clip import load as clip_load
from .iqa_weights import load_iqa_weights


class L2pooling(nn.Module):
    def __init__(self, filter_size=5, stride=2, channels=None, pad_off=0):
        super(L2pooling, self).__init__()
        self.padding = (filter_size - 2 )//2
        self.stride = stride
        self.channels = channels
        a = np.hanning(filter_size)[1:-1]
        g = torch.Tensor(a[:,None]*a[None,:])
        g = g/torch.sum(g)
        self.register_buffer('filter', g[None,None,:,:].repeat((self.channels,1,1,1)))

    def forward(self, input):
        input = input**2
        out = F.conv2d(input, self.filter, stride=self.stride, padding=self.padding, groups=input.shape[1])
        return (out+1e-12).sqrt()


@LOSS_REGISTRY.register()
class DISTS_VGG_Loss(nn.Module):
    def __init__(self, device:str = None, load_weights=True, weights_path:str = None):
        super(DISTS_VGG_Loss, self).__init__()

        vgg_pretrained_features = models.vgg16(pretrained=True).features
        self.stage1 = torch.nn.Sequential()
        self.stage2 = torch.nn.Sequential()
        self.stage3 = torch.nn.Sequential()
        self.stage4 = torch.nn.Sequential()
        self.stage5 = torch.nn.Sequential()
        for x in range(0,4):
            self.stage1.add_module(str(x), vgg_pretrained_features[x])
        self.stage2.add_module(str(4), L2pooling(channels=64))
        for x in range(5, 9):
            self.stage2.add_module(str(x), vgg_pretrained_features[x])
        self.stage3.add_module(str(9), L2pooling(channels=128))
        for x in range(10, 16):
            self.stage3.add_module(str(x), vgg_pretrained_features[x])
        self.stage4.add_module(str(16), L2pooling(channels=256))
        for x in range(17, 23):
            self.stage4.add_module(str(x), vgg_pretrained_features[x])
        self.stage5.add_module(str(23), L2pooling(channels=512))
        for x in range(24, 30):
            self.stage5.add_module(str(x), vgg_pretrained_features[x])

        for param in self.parameters():
            param.requires_grad = False

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1,-1,1,1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1,-1,1,1))

        self.chns = [3,64,128,256,512,512]
        self.register_parameter("alpha", nn.Parameter(torch.randn(1, sum(self.chns),1,1)))
        self.register_parameter("beta", nn.Parameter(torch.randn(1, sum(self.chns),1,1)))
        self.alpha.data.normal_(0.1,0.01)
        self.beta.data.normal_(0.1,0.01)
        if load_weights:
            load_iqa_weights(self, weights_path)

    def forward_once(self, x):
        h = (x-self.mean)/self.std
        h = self.stage1(h)
        h_relu1_2 = h
        h = self.stage2(h)
        h_relu2_2 = h
        h = self.stage3(h)
        h_relu3_3 = h
        h = self.stage4(h)
        h_relu4_3 = h
        h = self.stage5(h)
        h_relu5_3 = h
        return [x,h_relu1_2, h_relu2_2, h_relu3_3, h_relu4_3, h_relu5_3]

    def forward(self, x, y, require_grad=True, batch_average=True):
        if require_grad:
            feats0 = self.forward_once(x)
            feats1 = self.forward_once(y)
        else:
            with torch.no_grad():
                feats0 = self.forward_once(x)
                feats1 = self.forward_once(y)
        dist1 = 0
        dist2 = 0
        c1 = 1e-6
        c2 = 1e-6


        w_sum = self.alpha.sum() + self.beta.sum()
        alpha = torch.split(self.alpha/w_sum, self.chns, dim=1)
        beta = torch.split(self.beta/w_sum, self.chns, dim=1)

        for k in range(len(self.chns)):
            x_mean = feats0[k].mean([2,3], keepdim=True)
            y_mean = feats1[k].mean([2,3], keepdim=True)
            S1 = (2*x_mean*y_mean+c1)/(x_mean**2+y_mean**2+c1)
            dist1 = dist1+(alpha[k]*S1).sum(1,keepdim=True)

            x_var = ((feats0[k]-x_mean)**2).mean([2,3], keepdim=True)
            y_var = ((feats1[k]-y_mean)**2).mean([2,3], keepdim=True)
            xy_cov = (feats0[k]*feats1[k]).mean([2,3],keepdim=True) - x_mean*y_mean
            S2 = (2*xy_cov+c2)/(x_var+y_var+c2)
            dist2 = dist2+(beta[k]*S2).sum(1,keepdim=True)

        score = 1 - (dist1+dist2).squeeze()
        style = None
        if batch_average:
            return score.mean(), style
        else:
            return score, style


@LOSS_REGISTRY.register()
class DISTS_CLIP_ViT_Loss(nn.Module):
    def __init__(self, device:str = None, load_weights:bool = False, weights_path:str = None, loss_weight = 1.0):
        super(DISTS_CLIP_ViT_Loss, self).__init__()

        #initialize CLIP model and its preprocessor
        self.clip_model, _ = clip_load("ViT-B/32")
        self.outputs = []

        #define forward hook function
        def hook_fn(module, input, output):
            # output size would usually be (token_num, batch_size, hidden_dim)
            # we need to permute it to (batch_size, hidden_dim, token_num)
            output = output.permute(1, 2, 0).float()
            #remove CLS token
            output = output[:,:,1:]
            output = F.relu(output)
            self.outputs.append(output)

        #register forward hook for each resblock
        for idx, resblock in enumerate(self.clip_model.visual.transformer.resblocks):
            resblock.register_forward_hook(hook_fn)

        self.block_num = len(self.clip_model.visual.transformer.resblocks) + 1

        self.chns = [3, 768, 768, 768, 768, 768, 768, 768, 768, 768, 768, 768, 768]

        for param in self.parameters():
            param.requires_grad = False

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1,-1,1,1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1,-1,1,1))

        # Alpha/beta are frozen after loading author parameters.
        self.register_parameter("alpha", nn.Parameter(torch.randn(1, sum(self.chns), 1)))
        self.register_parameter("beta", nn.Parameter(torch.randn(1, sum(self.chns), 1)))

        #set alpha and beta distribution
        self.alpha.data.normal_(0.1, 0.01)
        self.beta.data.normal_(0.1, 0.01)

        if load_weights:
            load_iqa_weights(self, weights_path)

    def forward(self, img_x, img_y, require_grad=True, batch_average:bool = True):

        self.clip_model.eval()
        #input image check
        assert img_x.shape == img_y.shape
        flatten_x = img_x.reshape(img_x.size(0), img_x.size(1), -1)
        flatten_y = img_y.reshape(img_y.size(0), img_y.size(1), -1)
        if require_grad:
            #encode image x
            x = (img_x-self.mean)/self.std
            self.outputs = []
            self.outputs.append(flatten_x)
            self.clip_model.encode_image(x)
            x_features = self.outputs
            #encode image y
            y = (img_y-self.mean)/self.std
            self.outputs = []
            self.outputs.append(flatten_y)
            self.clip_model.encode_image(y)
            y_features = self.outputs
        else:
            with torch.no_grad():
                #encode image x
                x = (img_x-self.mean)/self.std
                self.outputs = []
                self.outputs.append(flatten_x)
                self.clip_model.encode_image(x)
                x_features = self.outputs
                #encode image y
                y = (img_y-self.mean)/self.std
                self.outputs = []
                self.outputs.append(flatten_y)
                self.clip_model.encode_image(y)
                y_features = self.outputs


        #setup parameters
        dist1 = 0
        dist2 = 0
        c1 = 1e-6
        c2 = 1e-6



        w_sum = self.alpha.sum() + self.beta.sum()
        alpha = torch.split(self.alpha/w_sum, self.chns, dim=1)
        beta = torch.split(self.beta/w_sum, self.chns, dim=1)

        for i in range(self.block_num):
            x_mean = x_features[i].mean(2, keepdim = True)
            y_mean = y_features[i].mean(2, keepdim = True)
            #output shape of x_mean and y_mean should be (1, channel, 1)
            S1 = (2*x_mean*y_mean+c1)/(x_mean**2+y_mean**2+c1)
            dist1 += (alpha[i] * S1).sum(1, keepdim = True)
            #output shape of dist1 should be (1, 1, 1)

            x_var = ((x_features[i] - x_mean)**2).mean(2, keepdim = True)
            y_var = ((y_features[i] - y_mean)**2).mean(2, keepdim = True)
            xy_cov = (x_features[i] * y_features[i]).mean(2, keepdim = True) - x_mean * y_mean
            S2 = (2*xy_cov+c2)/(x_var+y_var+c2)
            dist2 += (beta[i] * S2).sum(1, keepdim = True)

        score = 1 - (dist1 + dist2)
        if batch_average:
            score = score.mean()
        return score, None


@LOSS_REGISTRY.register()
class DISTS_ResNet_Loss(nn.Module):
    def __init__(self, load_weights:bool = False, weights_path:str = None, loss_weight = 1.0):
        super(DISTS_ResNet_Loss, self).__init__()

        #initialize ResNet model
        self.model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        self.visual = self.model

        for param in self.parameters():
            param.requires_grad = False

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1,-1,1,1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1,-1,1,1))

        self.block_num = 6

        self.chns = [3, 64, 256, 512, 1024, 2048]

        # Alpha/beta are frozen after loading author parameters.
        self.register_parameter("alpha", nn.Parameter(torch.randn(1, sum(self.chns), 1, 1)))
        self.register_parameter("beta", nn.Parameter(torch.randn(1, sum(self.chns), 1, 1)))

        #set alpha and beta distribution
        self.alpha.data.normal_(0.1, 0.01)
        self.beta.data.normal_(0.1, 0.01)

        if load_weights:
            load_iqa_weights(self, weights_path)

    def forward_once(self, x):
        h = (x-self.mean)/self.std
        h = h.type(self.visual.conv1.weight.dtype)
        h = self.visual.conv1(h)
        h = self.visual.bn1(h)
        h = self.visual.relu(h)
        h = self.visual.maxpool(h)
        h_stem = h
        h = self.visual.layer1(h)
        h_layer1 = h
        h = self.visual.layer2(h)
        h_layer2 = h
        h = self.visual.layer3(h)
        h_layer3 = h
        h = self.visual.layer4(h)
        h_layer4 = h
        return [x, h_stem, h_layer1, h_layer2, h_layer3, h_layer4]

    def forward(self, x, y, require_grad = True, batch_average:bool = True):
        self.visual.eval()

        assert x.shape == y.shape
        if require_grad:
            #encode image x
            x_features = self.forward_once(x)
            #encode image y
            y_features = self.forward_once(y)
        else:
            with torch.no_grad():
                #input image check
                #encode image x
                x_features = self.forward_once(x)
                #encode image y
                y_features = self.forward_once(y)


        #setup parameters
        dist1 = 0
        dist2 = 0
        c1 = 1e-6
        c2 = 1e-6



        w_sum = self.alpha.sum() + self.beta.sum()
        alpha = torch.split(self.alpha/w_sum, self.chns, dim=1)
        beta = torch.split(self.beta/w_sum, self.chns, dim=1)

        for i in range(self.block_num):
            x_mean = x_features[i].mean([2, 3], keepdim = True)
            y_mean = y_features[i].mean([2, 3], keepdim = True)
            #output shape of x_mean and y_mean should be (1, channel, 1, 1)
            S1 = (2*x_mean*y_mean+c1)/(x_mean**2+y_mean**2+c1)
            dist1 += (alpha[i] * S1).sum(1, keepdim = True)
            #output shape of dist1 should be (1, 1, 1, 1)

            x_var = ((x_features[i] - x_mean)**2).mean([2, 3], keepdim = True)
            y_var = ((y_features[i] - y_mean)**2).mean([2, 3], keepdim = True)
            xy_cov = (x_features[i] * y_features[i]).mean([2, 3], keepdim = True) - x_mean * y_mean
            S2 = (2*xy_cov+c2)/(x_var+y_var+c2)
            dist2 += (beta[i] * S2).sum(1, keepdim = True)

        score = 1 - (dist1 + dist2)
        if batch_average:
            score = score.mean()
        return score, None
