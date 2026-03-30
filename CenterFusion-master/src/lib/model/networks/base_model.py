from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from ..utils import _topk, _tranpose_and_gather_feat
from utils.ddd_utils import get_pc_hm
from utils.pointcloud import generate_pc_hm

import torch
import math
from torch import nn

def fill_fc_weights(layers):
    for m in layers.modules():
        if isinstance(m, nn.Conv2d):
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

class ECALayer(nn.Module):
    """
    基于 ECA 的通道注意力，通过 1D 卷积避免降维，自适应内核大小
    """
    def __init__(self, channel, gamma=2, b=1):
        super(ECALayer, self).__init__()
        t = int(abs((math.log2(channel) / gamma) + (b / gamma)))
        k = t if t % 2 else t + 1
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # 将 bias 设为 True，方便初始化为负值
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=True)
        self.sigmoid = nn.Sigmoid()

        # 初始化：为了让 Sigmoid 输出接近 0，从而使初始状态 x_out 接近 0
        nn.init.constant_(self.conv.bias, -5.0)
        nn.init.normal_(self.conv.weight, std=0.01)

    def forward(self, x):
        y = self.avg_pool(x)
        y = y.squeeze(-1).transpose(-1, -2)
        y = self.conv(y)
        y = y.transpose(-1, -2).unsqueeze(-1)
        return x * self.sigmoid(y)

class SpatialAttention(nn.Module):
    """
    基于 CBAM 的空间注意力机制
    """
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        # 将 bias 设为 True
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=True)
        self.sigmoid = nn.Sigmoid()
        
        # 初始化：同样设为负偏置，使输出接近 0
        nn.init.constant_(self.conv.bias, -5.0)
        nn.init.normal_(self.conv.weight, std=0.01)

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        y = torch.cat([avg_out, max_out], dim=1)
        y = self.conv(y)
        return x * self.sigmoid(y)

class ECBAM(nn.Module):
    """
    替换原有基于降维的全连接交叉注意力
    """
    def __init__(self, in_channels):
        super(ECBAM, self).__init__()
        self.channel_attention = ECALayer(in_channels)
        self.spatial_attention = SpatialAttention(kernel_size=7)

    def forward(self, img_feat, pc_feat):
        # 1. 前期级联
        x = torch.cat([img_feat, pc_feat], dim=1)
        # 2. ECBAM 通道自适应加权
        x_out = self.channel_attention(x)
        # 3. ECBAM 空间全局收缩
        x_out = self.spatial_attention(x_out)
        # 4. 残差直连 (保护机制，防止灾难性遗忘)
        return x_out + x


class BaseModel(nn.Module):
    def __init__(self, heads, head_convs, num_stacks, last_channel, opt=None):
        super(BaseModel, self).__init__()
        self.opt = opt
        if opt is not None and opt.head_kernel != 3:
          print('Using head kernel:', opt.head_kernel)
          head_kernel = opt.head_kernel
        else:
          head_kernel = 3
        
        self.num_stacks = num_stacks
        self.heads = heads
        self.secondary_heads = opt.secondary_heads
        
        last_channels = {head: last_channel for head in heads}
        for head in self.secondary_heads:
          last_channels[head] = last_channel+len(opt.pc_feat_lvl)
        
        for head in self.heads:
          classes = self.heads[head]
          head_conv = head_convs[head]
          if len(head_conv) > 0:
            out = nn.Conv2d(head_conv[-1], classes, 
                  kernel_size=1, stride=1, padding=0, bias=True)
            conv = nn.Conv2d(last_channels[head], head_conv[0],
                              kernel_size=head_kernel, 
                              padding=head_kernel // 2, bias=True)
            convs = [conv]
            for k in range(1, len(head_conv)):
                convs.append(nn.Conv2d(head_conv[k - 1], head_conv[k], 
                              kernel_size=1, bias=True))
            if len(convs) == 1:
              fc = nn.Sequential(conv, nn.ReLU(inplace=True), out)
            elif len(convs) == 2:
              fc = nn.Sequential(
                convs[0], nn.ReLU(inplace=True), 
                convs[1], nn.ReLU(inplace=True), out)
            elif len(convs) == 3:
              fc = nn.Sequential(
                  convs[0], nn.ReLU(inplace=True), 
                  convs[1], nn.ReLU(inplace=True), 
                  convs[2], nn.ReLU(inplace=True), out)
            elif len(convs) == 4:
              fc = nn.Sequential(
                  convs[0], nn.ReLU(inplace=True), 
                  convs[1], nn.ReLU(inplace=True), 
                  convs[2], nn.ReLU(inplace=True), 
                  convs[3], nn.ReLU(inplace=True), out)
            if 'hm' in head:
              fc[-1].bias.data.fill_(opt.prior_bias)
            else:
              fill_fc_weights(fc)
          else:
            fc = nn.Conv2d(last_channels[head], classes, 
                kernel_size=1, stride=1, padding=0, bias=True)
            if 'hm' in head:
              fc.bias.data.fill_(opt.prior_bias)
            else:
              fill_fc_weights(fc)

          self.__setattr__(head, fc)
        
        # 增加交叉注意力融合模块
        if self.opt is not None and self.opt.pointcloud:
           # Default skip_cbam to True if not present to avoid enabling if not requested? 
           # But user WANTS it. I added skip_cbam to opt.py with default False (implicit).
           # So if hasattr(opt, 'skip_cbam') is False, it defaults to False... Wait.
           # In opt.py, I added `self.parser.add_argument('--skip_cbam', action='store_true', ...)`
           # So opt.skip_cbam will exist and be False by default.
           if not getattr(self.opt, 'skip_cbam', False):
               fusion_channels = last_channel + len(self.opt.pc_feat_lvl)
               self.cross_modal_fusion = ECBAM(fusion_channels)


    def img2feats(self, x):
      raise NotImplementedError
    

    def imgpre2feats(self, x, pre_img=None, pre_hm=None):
      raise NotImplementedError


    def forward(self, x, pc_hm=None, pc_dep=None, calib=None):
      ## extract features from image
      feats = self.img2feats(x)
      out = []
      
      for s in range(self.num_stacks):
        z = {}

        ## Run the first stage heads
        for head in self.heads:
          if head not in self.secondary_heads:
            z[head] = self.__getattr__(head)(feats[s])

        if self.opt.pointcloud:
          ## get pointcloud heatmap
          if not self.training:
            if self.opt.disable_frustum:
              pc_hm = pc_dep
              if self.opt.normalize_depth:
                pc_hm[self.opt.pc_feat_channels['pc_dep']] /= self.opt.max_pc_dist
            else:
              pc_hm = generate_pc_hm(z, pc_dep, calib, self.opt)
          ind = self.opt.pc_feat_channels['pc_dep']
          z['pc_hm'] = pc_hm[:,ind,:,:].unsqueeze(1)

          ## Run the second stage heads  
          # 原版只是极其粗暴地 concat: sec_feats = torch.cat(sec_feats, 1)
          # 我们引入论文中的两阶多尺度特征融合(基于注意力机制)
          if getattr(self.opt, 'skip_cbam', False):
              sec_feats = torch.cat([feats[s], pc_hm], 1)
          elif hasattr(self, 'cross_modal_fusion'):
              sec_feats = self.cross_modal_fusion(feats[s], pc_hm)
          else:
              sec_feats = torch.cat([feats[s], pc_hm], 1)
          
          for head in self.secondary_heads:
            z[head] = self.__getattr__(head)(sec_feats)
        
        out.append(z)

      return out

