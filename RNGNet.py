"""RNGNet - Standalone 6-DoF Grasp Detection Network

This is a standalone implementation that includes all necessary components
without requiring imports from RegionNormalizedGrasp/ folder.
"""
import os
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur
from numba import njit


def _maybe_njit(*args, **kwargs):
    """Apply @njit only to plain Python functions; skip if already compiled by Cython."""
    def decorator(func):
        if type(func).__name__ == 'cython_function_or_method':
            return func
        return njit(*args, **kwargs)(func)
    return decorator

# =============================================================================
# Camera Configuration
# =============================================================================


def get_camera_intrinsic(camera='realsense'):
    """Get camera intrinsics."""
    if camera == 'kinect':
        return np.array([[631.55, 0, 638.43], [0, 631.21, 366.50], [0, 0, 1]],
                        dtype=np.float32)
    elif camera == 'realsense':
        return np.array([[927.17, 0, 651.32], [0, 927.37, 349.62], [0, 0, 1]],
                        dtype=np.float32)
    else:
        raise ValueError('Camera must be either "kinect" or "realsense".')


# =============================================================================
# Neural Network Components
# =============================================================================


class BasicBlock(nn.Module):
    """Basic Block for resnet 18 and resnet 34."""
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, kernel_size=3):
        super().__init__()
        self.residual_function = nn.Sequential(
            nn.Conv2d(in_channels,
                      out_channels,
                      kernel_size=kernel_size,
                      stride=stride,
                      padding=(kernel_size - 1) // 2,
                      bias=False), nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_channels,
                      out_channels * BasicBlock.expansion,
                      kernel_size=kernel_size,
                      padding=(kernel_size - 1) // 2,
                      bias=False),
            nn.BatchNorm2d(out_channels * BasicBlock.expansion))
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != BasicBlock.expansion * out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels,
                          out_channels * BasicBlock.expansion,
                          kernel_size=1,
                          stride=stride,
                          bias=False),
                nn.BatchNorm2d(out_channels * BasicBlock.expansion))

    def forward(self, x):
        return nn.LeakyReLU(inplace=True)(self.residual_function(x) +
                                          self.shortcut(x))


class BottleNeck(nn.Module):
    """Residual block for resnet over 50 layers."""
    expansion = 4

    def __init__(self, in_channels, out_channels, stride=1, kernel_size=3):
        super().__init__()
        self.residual_function = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_channels,
                      out_channels,
                      stride=stride,
                      kernel_size=kernel_size,
                      padding=(kernel_size - 1) // 2,
                      bias=False), nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_channels,
                      out_channels * BottleNeck.expansion,
                      kernel_size=1,
                      bias=False),
            nn.BatchNorm2d(out_channels * BottleNeck.expansion))
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels * BottleNeck.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels,
                          out_channels * BottleNeck.expansion,
                          stride=stride,
                          kernel_size=1,
                          bias=False),
                nn.BatchNorm2d(out_channels * BottleNeck.expansion))

    def forward(self, x):
        return nn.LeakyReLU(inplace=True)(self.residual_function(x) +
                                          self.shortcut(x))


class CoordResNet(nn.Module):
    """CoordResNet for patch feature extraction."""

    def __init__(self,
                 block,
                 in_dim,
                 num_planes,
                 num_blocks,
                 dedifferential=True,
                 gated=True,
                 cbam=False):
        super().__init__()
        self.dedifferential = dedifferential
        self.gated = gated
        self.cbam = cbam
        self.in_channels = num_planes[
            0] * 4 if block is BottleNeck else num_planes[0]
        self.conv_blocks = nn.ModuleList()
        if cbam:
            self.att_blocks = nn.ModuleList()
        if dedifferential:
            self.de_blocks = nn.ModuleList()
            self.de_blocks_coord = nn.ModuleList()
            self.embed_rgb = nn.Sequential(
                nn.Conv2d(in_channels=3,
                          out_channels=self.in_channels // 2,
                          kernel_size=1,
                          stride=1,
                          bias=False), nn.BatchNorm2d(self.in_channels // 2))
            self.embed_feat = nn.Sequential(
                nn.Conv2d(in_channels=in_dim - 3,
                          out_channels=self.in_channels // 2,
                          kernel_size=1,
                          stride=1,
                          bias=False), nn.BatchNorm2d(self.in_channels // 2))
            self.stem = nn.Sequential(
                nn.Conv2d(in_channels=self.in_channels,
                          out_channels=self.in_channels,
                          kernel_size=5,
                          stride=1,
                          padding=2,
                          bias=False), nn.BatchNorm2d(self.in_channels),
                nn.LeakyReLU(inplace=True))
        else:
            self.stem = nn.Sequential(
                nn.Conv2d(in_channels=in_dim,
                          out_channels=self.in_channels,
                          kernel_size=5,
                          stride=1,
                          padding=2,
                          bias=False), nn.BatchNorm2d(self.in_channels),
                nn.LeakyReLU(inplace=True))

        for i in range(len(num_blocks)):
            if dedifferential:
                if gated:
                    self.de_blocks_coord.append(
                        nn.Sequential(
                            nn.Conv2d(3, self.in_channels // 2, 1),
                            nn.BatchNorm2d(self.in_channels // 2),
                            nn.LeakyReLU(True),
                            nn.Conv2d(self.in_channels // 2, self.in_channels,
                                      1), nn.BatchNorm2d(self.in_channels),
                            nn.LeakyReLU(True),
                            nn.Conv2d(self.in_channels, self.in_channels, 1),
                            nn.Sigmoid()))
                else:
                    self.de_blocks.append(
                        nn.Sequential(
                            nn.Conv2d(self.in_channels, self.in_channels, 1),
                            nn.BatchNorm2d(self.in_channels)))
                    self.de_blocks_coord.append(
                        nn.Sequential(nn.Conv2d(3, self.in_channels, 1),
                                      nn.BatchNorm2d(self.in_channels)))
                self.conv_blocks.append(
                    self._make_layer(block, num_planes[i], num_blocks[i], 2))
            else:
                self.in_channels += 3
                self.conv_blocks.append(
                    self._make_layer(block, num_planes[i], num_blocks[i], 2))
            if cbam:
                from .resnet import ChannelAttention, SpatialAttention
                self.att_blocks.append(
                    nn.ModuleList([
                        ChannelAttention(self.in_channels),
                        SpatialAttention(kernel_size=5)
                    ]))

    def _make_layer(self, block, out_channels, num_block, stride):
        strides = [stride] + [1] * (num_block - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride))
            self.in_channels = out_channels * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        outs = []
        coord = x[:, 3:].clone()
        if self.dedifferential:
            x = torch.cat([self.embed_rgb(x[:, :3]),
                           self.embed_feat(coord)], 1)
            x = F.leaky_relu(x, inplace=True)
        x = self.stem(x)
        for i in range(len(self.conv_blocks)):
            if i > 0:
                coord = F.interpolate(coord, scale_factor=0.5, mode='nearest')
            if self.dedifferential:
                if self.gated:
                    spatial_gate = self.de_blocks_coord[i](coord)
                    x = self.conv_blocks[i](x * spatial_gate)
                else:
                    x = F.leaky_relu(self.de_blocks[i](x) +
                                     self.de_blocks_coord[i](coord),
                                     inplace=True)
                    x = self.conv_blocks[i](x)
            else:
                x = torch.cat([x, coord], 1)
                x = self.conv_blocks[i](x)
            if self.cbam:
                x = self.att_blocks[i][0](x) * x
                x = self.att_blocks[i][1](x) * x
            outs.append(x)
        return outs


class LinearLNReLU(nn.Sequential):

    def __init__(self, in_dim, out_dim) -> None:
        super().__init__()
        self.append(nn.Linear(in_dim, out_dim))
        self.append(nn.LayerNorm(out_dim))
        self.append(nn.ReLU(inplace=True))


class ResMLP(nn.Module):

    def __init__(self, in_dim, out_dim, expand=0.25) -> None:
        super().__init__()
        neck_dim = int(expand * out_dim)
        self.net = nn.Sequential(LinearLNReLU(in_dim, neck_dim),
                                 nn.Linear(neck_dim, out_dim),
                                 nn.LayerNorm(out_dim))

    def forward(self, x1, x2):
        return F.relu(x1 + self.net(x2), True)


@torch.no_grad()
def get_grasp_infos(theta_cls, theta_offset, width_reg):
    eps = 1e-6
    anchors = theta_cls.sigmoid().clip(eps, 1 - eps).max(1)[1].unsqueeze(1)
    da = torch.gather(theta_offset.clip(-0.5, 0.5), dim=1, index=anchors)
    w = torch.gather(width_reg, dim=1, index=anchors)
    theta_range = torch.pi
    anchor_step = theta_range / theta_cls.shape[1]
    theta = anchor_step * (anchors + da + 0.5) - theta_range / 2
    return torch.cat([theta, w], 1)


class PatchMultiGraspNet(nn.Module):
    """Multi-grasp prediction network for local patches."""

    def __init__(self,
                 k_cls,
                 theta_k_cls=6,
                 feat_dim=256,
                 anchor_w=60.0,
                 dropout_p=0.2,
                 model_type='small'):
        super().__init__()
        self.anchor_w = anchor_w
        self.dropout_p = dropout_p
        self.theta_k_cls = theta_k_cls
        self.k_cls = k_cls
        self.patch_dim = 6

        num_planes = [feat_dim // 2**(3 - i) for i in range(4)]
        blocks_dict = {
            'tiny': BasicBlock,
            'small': BasicBlock,
            'small-bottleneck': BottleNeck,
            'base': BottleNeck,
            'large': BottleNeck
        }
        num_blocks_dict = {
            'tiny': [1, 1, 1, 1],
            'small': [2, 2, 2, 2],
            'small-bottleneck': [2, 2, 2, 2],
            'base': [3, 3, 9, 3],
            'large': [3, 3, 27, 3]
        }
        num_blocks = num_blocks_dict[model_type]

        self.backbone = CoordResNet(blocks_dict[model_type],
                                    in_dim=self.patch_dim,
                                    num_planes=num_planes,
                                    num_blocks=num_blocks)
        if blocks_dict[model_type] is BottleNeck:
            feat_dim *= 4

        self.pool_layer = nn.AdaptiveAvgPool2d(1)
        info_dim, neck_dim = 2, 256

        self.theta_cls = nn.Sequential(LinearLNReLU(feat_dim, neck_dim),
                                       nn.Dropout(dropout_p),
                                       nn.Linear(neck_dim, theta_k_cls))
        self.theta_offset = nn.Sequential(LinearLNReLU(feat_dim, neck_dim),
                                          nn.Dropout(dropout_p),
                                          nn.Linear(neck_dim, theta_k_cls))
        self.width_reg = nn.Sequential(LinearLNReLU(feat_dim, neck_dim),
                                       nn.Dropout(dropout_p),
                                       nn.Linear(neck_dim, theta_k_cls))
        self.info_layer = LinearLNReLU(info_dim, 32)
        self.feat_layer = ResMLP(feat_dim + 32, feat_dim)
        self.anchor_cls = nn.Sequential(LinearLNReLU(feat_dim, neck_dim),
                                        nn.Dropout(dropout_p),
                                        nn.Linear(neck_dim, k_cls))
        self.offset_reg = nn.Sequential(LinearLNReLU(feat_dim, neck_dim),
                                        nn.Dropout(dropout_p),
                                        nn.Linear(neck_dim, k_cls * 3))

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, patches):
        patches = patches.permute(0, 3, 1, 2).contiguous()
        features = self.backbone(patches)
        feat_map = features[-1]
        feat_map = self.pool_layer(feat_map)
        f = feat_map.flatten(1)
        theta_cls = self.theta_cls(f)
        theta_offset = self.theta_offset(f)
        width_reg = self.width_reg(f)
        info = get_grasp_infos(theta_cls, theta_offset, width_reg)
        info = self.info_layer(info)
        f = self.feat_layer(f, torch.cat([f, info], 1))
        pred = self.anchor_cls(f)
        offset = self.offset_reg(f).view(-1, self.k_cls, 3)
        return features, pred, offset, theta_cls, theta_offset, width_reg


class HGGDResNet(nn.Module):
    """ResNet backbone for grasp detection."""

    def __init__(self, block, num_blocks, in_dim=3, planes=64):
        super().__init__()
        self.in_channels = planes * 4 if block is BottleNeck else planes
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=in_dim,
                      out_channels=self.in_channels,
                      kernel_size=7,
                      stride=2,
                      padding=3,
                      bias=False), nn.BatchNorm2d(self.in_channels),
            nn.LeakyReLU(inplace=True))
        self.conv2_x = self._make_layer(block, planes * 2, num_blocks[0], 2)
        self.conv3_x = self._make_layer(block, planes * 4, num_blocks[1], 2)
        self.conv4_x = self._make_layer(block, planes * 8, num_blocks[2], 2)
        self.conv5_x = self._make_layer(block, planes * 16, num_blocks[3], 2)
        self.embeddings = planes * 16 * block.expansion

    def _make_layer(self, block, out_channels, num_block, stride):
        strides = [stride] + [1] * (num_block - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride))
            self.in_channels = out_channels * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        o1 = self.conv1(x)
        o2 = self.conv2_x(o1)
        o3 = self.conv3_x(o2)
        o4 = self.conv4_x(o3)
        o5 = self.conv5_x(o4)
        return [o1, o2, o3, o4, o5]


class Backbone(nn.Module):
    """Backbone network using HGGDResNet."""

    def __init__(self, in_dim, planes=16, mode='50'):
        super().__init__()
        if mode == '18':
            self.net = HGGDResNet(BasicBlock, [2, 2, 2, 2],
                                  in_dim=in_dim,
                                  planes=planes)
        elif mode == '34':
            self.net = HGGDResNet(BasicBlock, [3, 4, 6, 3],
                                  in_dim=in_dim,
                                  planes=planes)
        elif mode == '50':
            self.net = HGGDResNet(BottleNeck, [3, 4, 6, 3],
                                  in_dim=in_dim,
                                  planes=planes // 4)
        else:
            raise RuntimeError(f'Backbone mode {mode} not found!')

    def forward(self, x):
        return self.net(x)


class convolution(nn.Module):

    def __init__(self,
                 in_dim,
                 out_dim,
                 kernel,
                 bias=False,
                 stride=1,
                 act=nn.ReLU):
        super(convolution, self).__init__()
        pad = (kernel - 1) // 2
        self.conv = nn.Sequential(
            nn.Conv2d(in_dim, out_dim, kernel, stride, pad, bias=bias),
            nn.BatchNorm2d(out_dim), act(inplace=True))

    def forward(self, x):
        return self.conv(x)


class trconvolution(nn.Module):

    def __init__(self,
                 in_dim,
                 out_dim,
                 padding=1,
                 output_padding=0,
                 act=nn.ReLU):
        super().__init__()
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(in_dim,
                               out_dim,
                               kernel_size=4,
                               stride=2,
                               padding=padding,
                               output_padding=output_padding,
                               bias=False), nn.BatchNorm2d(out_dim),
            act(inplace=True))

    def forward(self, x):
        return self.deconv(x)


class upsampleconvolution(nn.Module):

    def __init__(self, in_dim, out_dim, output_size=None, act=nn.ReLU):
        super().__init__()
        if output_size is None:
            self.deconv = nn.Sequential(
                nn.UpsamplingBilinear2d(scale_factor=2),
                nn.Conv2d(in_dim,
                          out_dim,
                          kernel_size=5,
                          padding=2,
                          bias=False), nn.BatchNorm2d(out_dim),
                act(inplace=True))
        else:
            self.deconv = nn.Sequential(
                nn.UpsamplingBilinear2d(size=output_size),
                nn.Conv2d(in_dim,
                          out_dim,
                          kernel_size=5,
                          padding=2,
                          bias=False), nn.BatchNorm2d(out_dim),
                act(inplace=True))

    def forward(self, x):
        return self.deconv(x)


def conv_with_dim_reshape(in_dim, mid_dim, out_dim, bias=True):
    return nn.Sequential(convolution(in_dim, mid_dim, 5, bias=bias),
                         nn.Conv2d(mid_dim, out_dim, 1, bias=bias))


class AnchorGraspNet(nn.Module):
    """Anchor-based grasp detection network."""

    def __init__(self,
                 mode='50',
                 ratio=1,
                 in_dim=3,
                 anchor_k=6,
                 mid_dim=32,
                 dropout=0.2,
                 feature_dim=128,
                 use_upsampling=False):
        super(AnchorGraspNet, self).__init__()
        self.ratio = ratio
        self.dropout_p = dropout
        self.trconv = nn.ModuleList()
        self.feature_dim = feature_dim
        # planes = feature_dim // 16, same as original code
        planes = self.feature_dim // 16
        self.backbone = Backbone(in_dim, planes, mode=mode)

        if dropout > 0:
            self.dropout = nn.Dropout2d(self.dropout_p)

        self.depth = 4
        channels = [
            max(8, self.feature_dim // (2**(i + 1)))
            for i in range(self.depth + 1)
        ]
        cur_dim = self.feature_dim
        output_sizes = [(40, 23), (80, 45)]

        for i, dim in enumerate(channels):
            if use_upsampling:
                if i < min(5 - np.log2(ratio), 2):
                    self.trconv.append(
                        upsampleconvolution(cur_dim, dim, output_sizes[i]))
                else:
                    self.trconv.append(upsampleconvolution(cur_dim, dim))
            else:
                if i < min(5 - np.log2(ratio), 2):
                    self.trconv.append(
                        trconvolution(cur_dim,
                                      dim,
                                      padding=(1, 2),
                                      output_padding=(0, 1)))
                else:
                    self.trconv.append(trconvolution(cur_dim, dim))
            cur_dim = dim

        cur_dim = channels[self.depth - int(np.log2(self.ratio))]
        self.hmap = conv_with_dim_reshape(channels[-1], mid_dim, 1)
        self.cls_mask_conv = conv_with_dim_reshape(cur_dim, mid_dim, anchor_k)
        self.theta_offset_conv = conv_with_dim_reshape(cur_dim, mid_dim,
                                                       anchor_k)
        self.width_offset_conv = conv_with_dim_reshape(cur_dim, mid_dim,
                                                       anchor_k)
        self.depth_offset_conv = conv_with_dim_reshape(cur_dim, mid_dim,
                                                       anchor_k)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        xs = self.backbone(x)
        if self.dropout_p > 0:
            xs[-1] = self.dropout(xs[-1])
        x = xs[-1]
        for i, layer in enumerate(self.trconv):
            x = layer(x + xs[self.depth - i])
            if x.shape[2] == 80:
                features = x
            if int(np.log2(self.ratio)) == self.depth - i:
                if self.dropout_p > 0:
                    x = self.dropout(x)
                cls_mask = self.cls_mask_conv(x)
                theta_offset = self.theta_offset_conv(x)
                width_offset = self.width_offset_conv(x)
                depth_offset = self.depth_offset_conv(x)
        loc_map = self.hmap(x)
        return (loc_map, cls_mask, theta_offset, depth_offset,
                width_offset), features.detach()


# =============================================================================
# Grasp Data Structures
# =============================================================================


class Grasp:
    """Single 6-DoF Grasp representation."""

    def __init__(self,
                 translation=None,
                 rotation=None,
                 height=None,
                 width=None,
                 depth=None,
                 score=0.0,
                 object_id=0):
        self.translation = np.zeros(
            (3, )) if translation is None else translation
        self.rotation = np.eye(3) if rotation is None else rotation
        self.height = 0.02 if height is None else height
        self.width = 0.08 if width is None else width
        self.depth = 0.02 if depth is None else depth
        self.score = score
        self.object_id = object_id

    def __repr__(self):
        lines = [
            f'Grasp: score:{self.score:.3f}, width:{self.width:.3f}, height:{self.height:.3f}, depth:{self.depth:.3f}',
            f'translation:{self.translation}', f'rotation:\n{self.rotation}'
        ]
        return '\n'.join(lines)

    def to_open3d_geometry(self, color=None, scale=1.0):
        """Convert grasp to Open3D geometry for visualization."""
        try:
            import open3d as o3d
        except ImportError:
            raise ImportError('open3d is required for visualization')

        finger_width = 0.004 * scale
        tail_length = 0.04
        depth_base = 0.02
        height = 0.002 * scale

        def create_mesh_box(width, height, depth):
            box = o3d.geometry.TriangleMesh()
            vertices = np.array([[0, 0, 0], [width, 0, 0], [0, 0, depth],
                                 [width, 0, depth], [0, height, 0],
                                 [width, height, 0], [0, height, depth],
                                 [width, height, depth]])
            triangles = np.array([[4, 7, 5], [4, 6, 7], [0, 2, 4], [2, 6, 4],
                                  [0, 1, 2], [1, 3, 2], [1, 5, 7], [1, 7, 3],
                                  [2, 3, 7], [2, 7, 6], [0, 4, 1], [1, 4, 5]])
            box.vertices = o3d.utility.Vector3dVector(vertices)
            box.triangles = o3d.utility.Vector3iVector(triangles)
            return box

        left = create_mesh_box(self.depth + depth_base + finger_width,
                               finger_width, height)
        right = create_mesh_box(self.depth + depth_base + finger_width,
                                finger_width, height)
        bottom = create_mesh_box(finger_width, self.width, height)
        tail = create_mesh_box(tail_length, finger_width, height)

        left_points = np.array(left.vertices)
        left_triangles = np.array(left.triangles)
        left_points[:, 0] -= depth_base + finger_width
        left_points[:, 1] -= self.width / 2 + finger_width
        left_points[:, 2] -= height / 2

        right_points = np.array(right.vertices)
        right_triangles = np.array(right.triangles) + 8
        right_points[:, 0] -= depth_base + finger_width
        right_points[:, 1] += self.width / 2
        right_points[:, 2] -= height / 2

        bottom_points = np.array(bottom.vertices)
        bottom_triangles = np.array(bottom.triangles) + 16
        bottom_points[:, 0] -= finger_width + depth_base
        bottom_points[:, 1] -= self.width / 2
        bottom_points[:, 2] -= height / 2

        tail_points = np.array(tail.vertices)
        tail_triangles = np.array(tail.triangles) + 24
        tail_points[:, 0] -= tail_length + finger_width + depth_base
        tail_points[:, 1] -= finger_width / 2
        tail_points[:, 2] -= height / 2

        vertices = np.concatenate(
            [left_points, right_points, bottom_points, tail_points], axis=0)
        vertices = vertices @ self.rotation.T + self.translation
        triangles = np.concatenate([
            left_triangles, right_triangles, bottom_triangles, tail_triangles
        ],
                                   axis=0)

        colors_val = np.array([[self.score, 0, 1 - self.score]])
        if color is not None:
            colors_val = np.array([color])
        colors_val = np.repeat(colors_val, len(vertices), axis=0)

        gripper = o3d.geometry.TriangleMesh()
        gripper.vertices = o3d.utility.Vector3dVector(vertices)
        gripper.triangles = o3d.utility.Vector3iVector(triangles)
        gripper.vertex_colors = o3d.utility.Vector3dVector(colors_val)
        return gripper


class GraspGroup:
    """Group of 6-DoF Grasps."""

    attr_list = [
        'translations', 'rotations', 'heights', 'widths', 'depths', 'scores',
        'object_ids'
    ]

    def __init__(self,
                 translations=None,
                 rotations=None,
                 heights=None,
                 widths=None,
                 depths=None,
                 scores=None,
                 object_ids=None):
        self.translations = np.zeros(
            (0, 3)) if translations is None else translations
        self.rotations = np.zeros(
            (self.size, 3, 3)) if rotations is None else rotations
        self.heights = np.zeros((self.size, )) if heights is None else heights
        self.widths = np.zeros((self.size, )) if widths is None else widths
        self.depths = np.zeros((self.size, )) if depths is None else depths
        self.scores = np.zeros((self.size, )) if scores is None else scores
        self.object_ids = -1 * np.ones(
            (self.size, )) if object_ids is None else object_ids
        for attr in self.attr_list:
            assert len(getattr(self, attr)) == self.size

    def __len__(self):
        return self.size

    @property
    def size(self):
        return self.translations.shape[0]

    def __getitem__(self, index):
        if isinstance(index, (int, np.integer)):
            return Grasp(translation=self.translations[index],
                         rotation=self.rotations[index],
                         height=self.heights[index],
                         width=self.widths[index],
                         depth=self.depths[index],
                         score=self.scores[index],
                         object_id=self.object_ids[index])
        elif isinstance(index, (slice, list, np.ndarray)):
            return GraspGroup(translations=self.translations[index],
                              rotations=self.rotations[index],
                              heights=self.heights[index],
                              widths=self.widths[index],
                              depths=self.depths[index],
                              scores=self.scores[index],
                              object_ids=self.object_ids[index])
        else:
            raise TypeError(
                f'unknown type "{type(index)}" for calling __getitem__ for GraspGroup'
            )

    def append(self, grasp: Grasp):
        self.translations = np.append(self.translations,
                                      grasp.translation[np.newaxis, :],
                                      axis=0)
        self.rotations = np.append(self.rotations,
                                   grasp.rotation[np.newaxis, :],
                                   axis=0)
        self.heights = np.append(self.heights, grasp.height)
        self.widths = np.append(self.widths, grasp.width)
        self.depths = np.append(self.depths, grasp.depth)
        self.scores = np.append(self.scores, grasp.score)
        self.object_ids = np.append(self.object_ids, grasp.object_id)

    def nms(self,
            translation_thresh=0.03,
            rotation_thresh=30.0 / 180.0 * np.pi):
        """Non-maximum suppression for grasps.

        Args:
            translation_thresh: Distance threshold in meters (default: 0.03).
            rotation_thresh: Rotation threshold in radians (default: 30°).
        """
        if len(self) == 0:
            return GraspGroup()

        # Simple greedy NMS following customgraspnetAPI
        keep = np.ones(len(self), dtype=bool)
        indices = np.argsort(self.scores)[::-1]

        for i in range(len(indices)):
            if not keep[indices[i]]:
                continue
            for j in range(i + 1, len(indices)):
                if not keep[indices[j]]:
                    continue
                # Check translation distance
                dist = np.linalg.norm(self.translations[indices[i]] -
                                      self.translations[indices[j]])
                if dist < translation_thresh:
                    # Check rotation angle
                    rot_diff = np.arccos(
                        np.clip(
                            (np.trace(self.rotations[indices[i]]
                                      @ self.rotations[indices[j]].T) - 1) / 2,
                            -1, 1))
                    if rot_diff < rotation_thresh:
                        keep[indices[j]] = False

        return self[np.where(keep)[0]]

    def to_open3d_geometry_list(self, scale=1.0):
        """Convert all grasps to Open3D geometry list."""
        return [
            self[i].to_open3d_geometry(scale=scale) for i in range(len(self))
        ]


class RectGrasp:
    """2D Rectangular Grasp representation."""

    def __init__(self,
                 center=None,
                 depth=0,
                 height=20,
                 width=20,
                 score=1,
                 theta=0,
                 gamma=0,
                 beta=0,
                 object_id=0):
        self.center = np.zeros((2, )) if center is None else center
        self.height = height
        self.width = width
        self.depth = depth
        self.score = score
        self.theta = theta
        self.gamma = gamma
        self.beta = beta
        self.object_id = object_id


class RectGraspGroup:
    """Group of 2D Rectangular Grasps."""

    attr_list = [
        'centers', 'heights', 'widths', 'depths', 'scores', 'thetas', 'betas',
        'gammas', 'object_ids'
    ]

    def __init__(self,
                 centers=None,
                 heights=None,
                 widths=None,
                 depths=None,
                 scores=None,
                 thetas=None,
                 betas=None,
                 gammas=None,
                 object_ids=None):
        self.centers = np.zeros((0, 2)) if centers is None else centers
        self.heights = np.zeros((self.size, )) if heights is None else heights
        self.widths = np.zeros((self.size, )) if widths is None else widths
        self.depths = np.zeros((self.size, )) if depths is None else depths
        self.scores = np.zeros((self.size, )) if scores is None else scores
        self.thetas = np.zeros((self.size, )) if thetas is None else thetas
        self.betas = np.zeros((self.size, )) if betas is None else betas
        self.gammas = np.zeros((self.size, )) if gammas is None else gammas
        self.object_ids = -1 * np.ones(
            (self.size, )) if object_ids is None else object_ids

    def __len__(self):
        return self.size

    @property
    def size(self):
        return self.centers.shape[0]

    def __getitem__(self, index):
        if isinstance(index, (int, np.integer)):
            return RectGrasp(center=self.centers[index],
                             height=self.heights[index],
                             width=self.widths[index],
                             depth=self.depths[index],
                             score=self.scores[index],
                             theta=self.thetas[index],
                             gamma=self.gammas[index],
                             beta=self.betas[index],
                             object_id=self.object_ids[index])
        elif isinstance(index, (slice, list, np.ndarray)):
            return RectGraspGroup(centers=self.centers[index],
                                  heights=self.heights[index],
                                  widths=self.widths[index],
                                  depths=self.depths[index],
                                  scores=self.scores[index],
                                  thetas=self.thetas[index],
                                  gammas=self.gammas[index],
                                  betas=self.betas[index],
                                  object_ids=self.object_ids[index])
        else:
            raise TypeError(
                f'unknown type "{type(index)}" for calling __getitem__ for RectGraspGroup'
            )

    def append(self, grasp: RectGrasp):
        self.centers = np.vstack([self.centers, grasp.center[np.newaxis, :]])
        self.heights = np.append(self.heights, grasp.height)
        self.widths = np.append(self.widths, grasp.width)
        self.depths = np.append(self.depths, grasp.depth)
        self.scores = np.append(self.scores, grasp.score)
        self.thetas = np.append(self.thetas, grasp.theta)
        self.betas = np.append(self.betas, grasp.beta)
        self.gammas = np.append(self.gammas, grasp.gamma)
        self.object_ids = np.append(self.object_ids, grasp.object_id)


# =============================================================================
# Post-processing Functions
# =============================================================================


def anchor_output_process(loc_map,
                          cls_mask,
                          theta_offset,
                          depth_offset,
                          width_offset,
                          sigma=10):
    """Post-process network outputs."""
    loc_map = torch.clamp(torch.sigmoid(loc_map), min=1e-4, max=1 - 1e-4)
    loc_map = gaussian_blur(loc_map, kernel_size=9, sigma=sigma)
    loc_map_gaussian = loc_map.detach().cpu().numpy().squeeze()
    cls_mask = torch.clamp(torch.sigmoid(cls_mask), min=1e-4, max=1 - 1e-4)
    cls_mask = cls_mask.detach().cpu().numpy().squeeze()
    theta_offset = torch.clamp(theta_offset.detach(), -0.5,
                               0.5).cpu().numpy().squeeze()
    depth_offset = torch.clamp(depth_offset.detach(), -0.5,
                               0.5).cpu().numpy().squeeze()
    width_offset = torch.clamp(width_offset.detach(), -0.5,
                               0.5).cpu().numpy().squeeze()
    return loc_map_gaussian, cls_mask, theta_offset, depth_offset, width_offset


@_maybe_njit(fastmath=True)
def get_thetas_widths(theta_cls,
                      theta_offset,
                      width_reg,
                      anchor_w,
                      rotation_num,
                      log_width=True):
    """Extract theta and width from classification results."""
    thetas = np.zeros((0, ))
    widths_6d = np.zeros((0, ))
    center_num = theta_cls.shape[0]
    anchor_k = theta_cls.shape[1]
    for i in range(center_num):
        theta_clss = np.argsort(theta_cls[i])
        for anchor_cls in theta_clss[::-1][:rotation_num]:
            da = theta_offset[i, anchor_cls]
            theta_range = np.pi
            anchor_step = theta_range / anchor_k
            theta = anchor_step * (anchor_cls + da + 0.5) - theta_range / 2
            thetas = np.hstack((thetas, np.array([theta])))
            dw = width_reg[i, anchor_cls]
            if log_width:
                w = anchor_w * np.exp(dw) / 1e3
            else:
                w = anchor_w * dw / 1e3
            widths_6d = np.hstack((widths_6d, np.array([w])))
    return thetas, widths_6d


@_maybe_njit(fastmath=True)
def faster_detect_2d(loc_map, local_max, anchor_clss, grid_points,
                     theta_offset, depth_offset, width_offset, rotation_num,
                     anchor_k, anchor_w, anchor_z, grasp_nms, center_num):
    """Fast 2D grasp detection using numba."""
    centers = np.zeros((0, 2))
    scores = np.zeros((0, ))
    depths = np.zeros((0, ))
    thetas = np.zeros((0, ))
    widths = np.zeros((0, ))
    for i in range(len(local_max)):
        if len(centers) >= center_num:
            break
        for anchor_cls in anchor_clss[i, ::-1][:rotation_num]:
            if len(centers) >= center_num:
                break
            pos = (anchor_cls, grid_points[i, 0], grid_points[i, 1])
            da = theta_offset[pos]
            dz = depth_offset[pos]
            dw = width_offset[pos]
            depth = dz * anchor_z * 2
            w = anchor_w * np.exp(dw)
            theta_range = np.pi
            anchor_step = theta_range / anchor_k
            theta = anchor_step * (anchor_cls + da + 0.5) - theta_range / 2
            score = loc_map[local_max[i, 0], local_max[i, 1]]
            isnew = True
            if grasp_nms > 0 and len(centers) > 0:
                center_dis = np.sqrt(
                    np.sum(np.square(centers - local_max[i]), axis=1))
                angle_dis = np.abs(thetas - theta)
                angle_dis = np.minimum(np.pi - angle_dis, angle_dis)
                mask = np.logical_and(center_dis < grasp_nms, angle_dis
                                      < np.pi / 6)
                isnew = not mask.any()
            if isnew:
                centers = np.vstack((centers, np.expand_dims(local_max[i], 0)))
                thetas = np.hstack((thetas, np.array([theta])))
                scores = np.hstack((scores, np.array([score])))
                depths = np.hstack((depths, np.array([depth])))
                widths = np.hstack((widths, np.array([w])))
    return centers, widths, depths, scores, thetas


@_maybe_njit(fastmath=True)
def center_nms(local_max, grasp_nms, center_num):
    """Non-maximum suppression for centers."""
    centers = np.zeros((0, 2))
    for i in range(len(local_max)):
        if len(centers) >= center_num:
            break
        isnew = True
        if grasp_nms > 0 and len(centers) > 0:
            center_dis = np.sum((centers - local_max[i])**2, axis=1)
            mask = (center_dis < grasp_nms**2)
            isnew = not mask.any()
        if isnew:
            centers = np.vstack((centers, np.expand_dims(local_max[i], 0)))
    thetas = np.zeros((len(centers), ))
    scores = np.zeros((len(centers), ))
    depths = np.zeros((len(centers), ))
    widths = np.zeros((len(centers), ))
    return centers, widths, depths, scores, thetas


def select_2d_center(loc_maps,
                     center_num,
                     reduce='max',
                     grid_size=20,
                     use_local_max=False,
                     overlap=1):
    """Select 2D grasp centers from location map."""
    if isinstance(loc_maps, np.ndarray):
        loc_maps = np.copy(loc_maps)
    else:
        loc_maps = loc_maps.clone()
    if len(loc_maps.shape) == 2:
        loc_maps = loc_maps[None]
    if not use_local_max and isinstance(loc_maps, np.ndarray):
        loc_maps = torch.from_numpy(loc_maps).cuda()

    batch_size = loc_maps.shape[0]
    center_2ds = []

    if use_local_max:
        from skimage.feature import peak_local_max
        for i in range(batch_size):
            loc_map = loc_maps[i]
            local_max = peak_local_max(loc_map,
                                       min_distance=grid_size,
                                       threshold_abs=0,
                                       num_peaks=center_num)
            center_2ds.append(local_max)
    else:
        new_size = (loc_maps.shape[1] // grid_size,
                    loc_maps.shape[2] // grid_size)
        if reduce == 'avg':
            heat_grids = F.avg_pool2d(loc_maps[None], grid_size).squeeze()
        elif reduce == 'max':
            heat_grids = F.max_pool2d(loc_maps[None], grid_size).squeeze()
        else:
            raise RuntimeError(f'Unrecognized reduce: {reduce}')
        heat_grids = heat_grids.view((batch_size, -1))

        for i in range(batch_size):
            local_idx = torch.topk(heat_grids[i],
                                   k=min(heat_grids.shape[1], center_num),
                                   dim=0)[1]
            local_max = np.zeros((len(local_idx), 2), dtype=np.int64)
            local_max[:, 0] = torch.div(local_idx,
                                        new_size[1],
                                        rounding_mode='floor').cpu().numpy()
            local_max[:, 1] = (local_idx % new_size[1]).cpu().numpy()

            # Get local max in grid
            top = local_max[:, 0] * grid_size - overlap
            bottom = (local_max[:, 0] + 1) * grid_size + overlap
            top = np.maximum(0, top)
            bottom = np.minimum(bottom, loc_maps.shape[1] - 1)
            left = local_max[:, 1] * grid_size - overlap
            right = (local_max[:, 1] + 1) * grid_size + overlap
            left = np.maximum(0, left)
            right = np.minimum(right, loc_maps.shape[2] - 1)

            # Find local max in each region
            for j in range(len(local_max)):
                local_area = loc_maps[i, top[j]:bottom[j],
                                      left[j]:right[j]].cpu().numpy()
                if local_area.size > 0:
                    grid_idx = np.unravel_index(np.argmax(local_area),
                                                local_area.shape)
                    local_max[j, 0] = top[j] + grid_idx[0]
                    local_max[j, 1] = left[j] + grid_idx[1]
                else:
                    local_max[j,
                              0] = local_max[j, 0] * grid_size + grid_size // 2
                    local_max[j,
                              1] = local_max[j, 1] * grid_size + grid_size // 2

            center_2ds.append(local_max)

    return center_2ds


def detect_2d_grasp(loc_map,
                    cls_mask,
                    theta_offset,
                    depth_offset,
                    width_offset,
                    ratio,
                    grid_size=20,
                    anchor_k=6,
                    anchor_w=75.0,
                    anchor_z=20.0,
                    mask_thre=0.01,
                    center_num=1,
                    rotation_num=1,
                    reduce='max',
                    grasp_nms=8):
    """Detect 2D grasps from network outputs."""
    local_max = select_2d_center(loc_map,
                                 center_num * 3,
                                 grid_size=grid_size,
                                 reduce=reduce)[0]

    loc_map = loc_map.squeeze()
    qualitys = loc_map[local_max[:, 0], local_max[:, 1]]
    quality_mask = (qualitys > mask_thre)
    local_max = local_max[quality_mask]
    grid_points = local_max // ratio
    cls_qualitys = cls_mask[:, grid_points[:, 0], grid_points[:, 1]].T
    anchor_clss = np.argsort(cls_qualitys)

    centers, widths, depths, scores, thetas = faster_detect_2d(
        loc_map, local_max, anchor_clss, grid_points, theta_offset,
        depth_offset, width_offset, rotation_num, anchor_k, anchor_w, anchor_z,
        grasp_nms, center_num)

    return RectGraspGroup(centers=np.array(centers, dtype=np.int64),
                          heights=np.full((len(centers), ), 25),
                          widths=np.array(widths),
                          depths=np.array(depths),
                          scores=np.array(scores),
                          thetas=np.array(thetas))


@_maybe_njit(fastmath=True)
def faster_detect_6d(pred_gammas, pred_betas, offset, scores, local_centers,
                     anchor_idxs, thetas, widths, k, intrinsics):
    """Fast 6D grasp detection using numba."""
    pred_grasp = np.zeros((0, 8))
    cur_grasp = np.zeros((k, 8))
    center_2ds = np.zeros((0, 2))
    center_depths = np.zeros((0, ))
    cur_offsets = np.zeros((k, 3))

    for i in range(len(pred_gammas)):
        for j in range(k):
            cur_offsets[j] = offset[i, anchor_idxs[i, j]]
        cur_centers = local_centers[i] + cur_offsets
        cur_grasp[:, :3] = cur_centers
        cur_grasp[:, 3] = thetas[i]
        cur_grasp[:, 4] = pred_gammas[i]
        cur_grasp[:, 5] = pred_betas[i]
        cur_grasp[:, 6] = widths[i]
        cur_grasp[:, 7] = scores[i]
        pred_grasp = np.vstack((pred_grasp, cur_grasp))

        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]
        cur_center_2ds = np.zeros((k, 2))
        cur_center_2ds[:, 0] = cur_centers[:, 0] / cur_centers[:, 2] * fx + cx
        cur_center_2ds[:, 1] = cur_centers[:, 1] / cur_centers[:, 2] * fy + cy
        center_2ds = np.vstack((center_2ds, cur_center_2ds))
        center_depths = np.concatenate(
            (center_depths, cur_centers[:, 2] * 1e3))

    return pred_grasp, center_2ds, center_depths


def get_rotation(thetas, gammas, betas):
    """Compute rotation matrices from theta, gamma, beta angles."""
    rotations = np.zeros((len(thetas), 3, 3))
    rotations[:, 0, 1] = -np.cos(thetas)
    rotations[:, 0, 2] = -np.sin(thetas)
    rotations[:, 1, 1] = np.sin(thetas)
    rotations[:, 1, 2] = -np.cos(thetas)
    rotations[:, 2, 0] = 1

    # Rotate by gamma around z-axis
    R = np.zeros((len(thetas), 3, 3))
    R[:, 0, 0] = np.cos(gammas)
    R[:, 0, 1] = -np.sin(gammas)
    R[:, 1, 0] = np.sin(gammas)
    R[:, 1, 1] = np.cos(gammas)
    R[:, 2, 2] = 1
    rotations = rotations @ R

    # Rotate by beta around y-axis
    R = np.zeros((len(thetas), 3, 3))
    R[:, 0, 0] = np.cos(betas)
    R[:, 0, 2] = np.sin(betas)
    R[:, 1, 1] = 1
    R[:, 2, 0] = -np.sin(betas)
    R[:, 2, 2] = np.cos(betas)
    rotations = rotations @ R

    return rotations


def detect_6d_grasp_multi(thetas,
                          widths_6d,
                          pred,
                          offset,
                          valid_center_list,
                          anchors,
                          alpha=0.02,
                          k=5):
    """Detect 6D grasps from network predictions."""
    # anchor_num is the number of bins per dimension (gamma or beta)
    # anchors['gamma'] has anchor_num elements, anchors['beta'] has anchor_num elements
    # pred has anchor_num^2 classes (all combinations of gamma and beta bins)
    anchor_num = len(anchors['gamma'])
    pred = torch.sigmoid(pred)
    offset = alpha * torch.clip(offset, -1, 1)

    scores, anchor_idxs = torch.topk(pred, k, 1)
    local_centers = valid_center_list[0].cpu().numpy()
    offset = offset.cpu().numpy()
    scores = scores.cpu().numpy()
    anchor_idxs = anchor_idxs.cpu().numpy()

    gamma_idxs = (anchor_idxs % anchor_num).flatten()
    beta_idxs = (anchor_idxs // anchor_num).flatten()
    norm_gammas = anchors['gamma'][gamma_idxs].cpu().numpy().reshape(
        anchor_idxs.shape)
    norm_betas = anchors['beta'][beta_idxs].cpu().numpy().reshape(
        anchor_idxs.shape)

    pred_gammas = norm_gammas * np.pi / 2
    pred_betas = norm_betas * np.pi / 2

    intrinsics = get_camera_intrinsic()
    pred_grasp, center_2ds, center_depths = faster_detect_6d(
        pred_gammas, pred_betas, offset, scores, local_centers, anchor_idxs,
        thetas, widths_6d, k, intrinsics)

    gamma_mask = (np.abs(pred_grasp[:, 4]) < np.pi / 3).reshape(-1)
    pred_grasp = pred_grasp[gamma_mask]

    rotations = get_rotation(pred_grasp[:, 3], pred_grasp[:, 4], pred_grasp[:,
                                                                            5])

    if len(pred_grasp) > 0:
        pred_6d_gg = GraspGroup(translations=pred_grasp[:, :3],
                                rotations=rotations,
                                widths=pred_grasp[:, 6],
                                depths=alpha * np.ones(pred_grasp.shape[0]),
                                scores=pred_grasp[:, 7],
                                heights=alpha * np.ones(pred_grasp.shape[0]))
    else:
        pred_6d_gg = GraspGroup()

    return pred_grasp, pred_6d_gg


def center2dtopc(rect_ggs,
                 center_num,
                 depths,
                 output_size,
                 append_random_center=True,
                 is_training=True):
    """Convert 2D centers to 3D point cloud coordinates."""
    batch_size = depths.shape[0]
    center_batch_pc = []

    scale_x, scale_y = 1280 / output_size[0], 720 / output_size[1]

    for i in range(batch_size):
        center_2d = rect_ggs[i].centers.copy()

        if append_random_center and len(center_2d) < center_num:
            random_local_max = np.random.rand(center_num - len(center_2d), 2)
            random_local_max = np.vstack([
                (random_local_max[:, 0] * output_size[0]).astype(np.int32),
                (random_local_max[:, 1] * output_size[1]).astype(np.int32),
            ]).T
            center_2d = np.vstack([center_2d, random_local_max])

        center_2d[:, 0] = (center_2d[:, 0] * scale_x).astype(np.int32)
        center_2d[:, 1] = (center_2d[:, 1] * scale_y).astype(np.int32)

        # Clamp to valid range to avoid index out of bounds
        # depths is (batch, W, H), so shape[1]=W, shape[2]=H
        depth_w, depth_h = depths.shape[1], depths.shape[2]
        center_2d[:, 0] = np.clip(center_2d[:, 0], 0, depth_w - 1)
        center_2d[:, 1] = np.clip(center_2d[:, 1], 0, depth_h - 1)

        d = depths[i, center_2d[:, 0], center_2d[:, 1]].float()
        mask = (d != 0)

        intrinsics = get_camera_intrinsic()
        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]

        # Use the same device as depths tensor
        device = depths.device
        center_tensor = torch.from_numpy(center_2d).to(dtype=torch.float32,
                                                       device=device)
        delta_d = torch.from_numpy(rect_ggs[i].depths).to(device=device)
        z = (d + delta_d) / 1000.0
        x = z / fx * (center_tensor[:, 0] - cx)
        y = z / fy * (center_tensor[:, 1] - cy)
        pc_tensor = torch.vstack([x, y, z]).T

        # Handle zero depth
        idxs = torch.nonzero(~mask).cpu().numpy().squeeze(-1)
        for j in idxs:
            x_pt, y_pt = center_2d[j, 0], center_2d[j, 1]
            neighbor = 8
            x_range = slice(max(0, x_pt - neighbor),
                            min(depth_w - 1, x_pt + neighbor))
            y_range = slice(max(0, y_pt - neighbor),
                            min(depth_h - 1, y_pt + neighbor))
            neighbor_depths = depths[i, x_range, y_range]
            depth_mask = (neighbor_depths > 0)
            if not depth_mask.any():
                cur_d = d.mean()
            else:
                cur_d = neighbor_depths[depth_mask].float().median(
                ) + delta_d[j]
            mask[j] = True
            z_val = cur_d / 1000.0
            x_val = z_val / fx * (center_2d[j, 0] - cx)
            y_val = z_val / fy * (center_2d[j, 1] - cy)
            pc_tensor[j] = torch.tensor([x_val, y_val, z_val], device='cuda')

        rect_ggs[i] = rect_ggs[i][mask.cpu().numpy()]
        rect_ggs[i].actual_depths = pc_tensor[:, 2].cpu().numpy(
        ) * 1000.0 * scale_x

        if is_training:
            pc_tensor += torch.randn(*pc_tensor.shape, device='cuda') * 5e-3

        center_batch_pc.append(pc_tensor)

    return center_batch_pc, mask.cpu().numpy()


# =============================================================================
# Collision Detection
# =============================================================================


class ModelFreeCollisionDetector:
    """Model-free collision detector for grasps."""

    def __init__(self, scene_points, voxel_size=0.005, mode='graspnet'):
        self.mode = mode
        self.voxel_size = voxel_size

        if mode == 'graspnet':
            self.height = 0.01
            self.finger_width = 0.01
            self.delta_width = 0
            self.finger_length = 0.04
            self.depth = 0.02
        else:
            raise ValueError(f'Invalid collision detection mode: {mode}')

        # Simple downsampling
        if isinstance(scene_points, torch.Tensor):
            scene_points = scene_points.cpu().numpy()
        if len(scene_points.shape) == 3:
            scene_points = scene_points.squeeze()

        # Voxel downsampling
        pcd = np.floor(scene_points / voxel_size).astype(np.int32)
        _, idx = np.unique(pcd, axis=0, return_index=True)
        self.scene_points = scene_points[idx]

    def detect(self, grasp_group, approach_dist=0.05):
        """Detect collisions for grasps."""
        T = grasp_group.translations.astype(np.float32)
        R = grasp_group.rotations.astype(np.float32).reshape(-1, 3, 3)

        heights = np.full((grasp_group.size, 1), self.height, dtype=np.float32)
        depths = np.full((grasp_group.size, 1), self.depth, dtype=np.float32)
        widths = grasp_group.widths[:, None].astype(
            np.float32) + self.delta_width
        points = self.scene_points[None, ...].astype(np.float32)

        # Transform points to grasp frame
        targets = np.matmul(points - T[:, None, :], R)

        # Collision detection masks
        mask1 = ((targets[..., 2] > -heights / 2) &
                 (targets[..., 2] < heights / 2))
        mask2 = ((targets[..., 0] > depths - self.finger_length) &
                 (targets[..., 0] < depths))
        mask3 = (targets[..., 1] > -(widths / 2 + self.finger_width))
        mask4 = (targets[..., 1] < -widths / 2)
        mask5 = (targets[..., 1] < (widths / 2 + self.finger_width))
        mask6 = (targets[..., 1] > widths / 2)
        mask7 = ((targets[..., 0] <= depths - self.finger_length) &
                 (targets[..., 0] > depths - self.finger_length -
                  self.finger_width - approach_dist))

        depth_mask = (mask1 & mask2)
        left_mask = (depth_mask & mask3 & mask4)
        right_mask = (depth_mask & mask5 & mask6)
        shifting_mask = (mask1 & mask3 & mask5 & mask7)

        mask_between = (depth_mask & (~mask4) & (~mask6))
        mask_between = (mask_between.sum(1) > 2)

        finger_mask = (left_mask | right_mask)
        mask_finger = (finger_mask.sum(1) <= 0)
        mask_shift = (shifting_mask.sum(1) <= 0)

        no_collision_mask = (mask_between & mask_finger & mask_shift)
        return no_collision_mask


def collision_detect(points_all, pred_gg, mode='graspnet'):
    """Collision detection wrapper."""
    if isinstance(points_all, torch.Tensor):
        cloud = points_all[:, :3].clone()
        if len(cloud.shape) == 3:
            cloud = cloud.squeeze(0)
        cloud = cloud.cpu().numpy()
    else:
        cloud = points_all[:, :3]

    mfcdetector = ModelFreeCollisionDetector(cloud, voxel_size=0.01, mode=mode)
    no_collision_mask = mfcdetector.detect(pred_gg, approach_dist=0.05)
    collision_free_gg = pred_gg[no_collision_mask]
    return collision_free_gg, no_collision_mask


# =============================================================================
# Main RNGNet Class
# =============================================================================


class RngNet:
    """RNGNet wrapper for 6-DoF grasp detection.

    This class provides a high-level interface for grasp detection using the Region Normalized Grasp Network (RNGNet).
    """

    # Default parameters matching demo.py
    DEFAULT_PARAMS = {
        'input_h': 360,
        'input_w': 640,
        'sigma': 10,
        'ratio': 8,
        'anchor_k': 6,
        'hggd_anchor_w': 75.0,
        'anchor_z': 20.0,
        'grid_size': 12,
        'center_num': 48,
        'patch_size': 64,
        'alpha': 0.02,
        'embed_dim': 256,
        'anchor_w': 60.0,
        'anchor_num': 7,
        'heatmap_thres': 0.01,
        'local_k': 10,
        'local_thres': 0.01,
    }

    def __init__(self,
                 checkpoint_path=None,
                 intrinsics=None,
                 device='cuda',
                 use_anchornet=True,
                 params=None,
                 camera='realsense'):
        """Initialize RNGNet.

        Args:
            checkpoint_path: Path to model checkpoint. If None, auto-detects based on camera.
            intrinsics: Camera intrinsics matrix. If None, uses default for camera type.
            device: Device to run inference on.
            use_anchornet: Whether to use AnchorNet for heatmap-based detection.
            params: Dictionary of hyperparameters to override defaults.
            camera: Camera type ('realsense' or 'kinect'), used to auto-select checkpoint.
        """
        self.device = device
        self.use_anchornet = use_anchornet
        self.camera = camera

        # Set parameters
        self.params = self.DEFAULT_PARAMS.copy()
        if params:
            self.params.update(params)

        # Set checkpoint path
        if checkpoint_path is None:
            # Auto-detect checkpoint based on camera type
            camera_checkpoint_paths = {
                'realsense': [
                    f'./{camera}.pth',
                    f'./{camera}.tar',
                    f'./checkpoints/{camera}.pth',
                    f'./checkpoints/{camera}.tar',
                    f'./checkpoints/checkpoint_{camera}.pth',
                    f'./checkpoints/checkpoint_{camera}.tar',
                ],
                'kinect': [
                    f'./{camera}.pth',
                    f'./{camera}.tar',
                    f'./checkpoints/{camera}.pth',
                    f'./checkpoints/{camera}.tar',
                    f'./checkpoints/checkpoint_{camera}.pth',
                    f'./checkpoints/checkpoint_{camera}.tar',
                ]
            }

            # Try camera-specific paths first
            if camera in camera_checkpoint_paths:
                for path in camera_checkpoint_paths[camera]:
                    if os.path.exists(path):
                        checkpoint_path = path
                        break

            # Fall back to generic paths
            if checkpoint_path is None:
                default_paths = [
                    './checkpoint.tar',
                    './checkpoint.pth',
                    './rngnet.tar',
                    './rngnet.pth',
                    './checkpoints/checkpoint.tar',
                    './checkpoints/checkpoint.pth',
                ]
                for path in default_paths:
                    if os.path.exists(path):
                        checkpoint_path = path
                        break

            if checkpoint_path is None:
                raise ValueError(
                    f"No checkpoint found for camera '{camera}'. "
                    f'Please specify checkpoint_path or place checkpoint at '
                    f'./{camera}.pth (or .tar)')
        self.checkpoint_path = checkpoint_path

        # Set intrinsics
        if intrinsics is None:
            intrinsics = get_camera_intrinsic(camera)
        self.intrinsics = intrinsics

        # Build and load models
        self._build_models()
        self._load_checkpoint()

    def _build_models(self):
        """Build model architectures."""
        if self.use_anchornet:
            self.anchornet = AnchorGraspNet(in_dim=4,
                                            ratio=self.params['ratio'],
                                            anchor_k=self.params['anchor_k'],
                                            mode='50',
                                            mid_dim=32,
                                            dropout=0.0,
                                            feature_dim=128).to(self.device)
        else:
            self.anchornet = None

        self.localnet = PatchMultiGraspNet(k_cls=self.params['anchor_num']**2,
                                           theta_k_cls=6,
                                           feat_dim=self.params['embed_dim'],
                                           anchor_w=self.params['anchor_w'],
                                           dropout_p=0.2,
                                           model_type='small').to(self.device)

        # Initialize anchors
        basic_ranges = torch.linspace(-1, 1,
                                      self.params['anchor_num'] + 1).cuda()
        basic_anchors = (basic_ranges[1:] + basic_ranges[:-1]) / 2
        self.anchors = {
            'gamma': basic_anchors.clone(),
            'beta': basic_anchors.clone()
        }

    def _load_checkpoint(self):
        """Load model checkpoint."""
        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(
                f'Checkpoint not found: {self.checkpoint_path}')

        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)

        # Filter out profiling keys (total_ops, total_params) from state_dict
        def filter_profiling_keys(state_dict):
            """Remove profiling keys like total_ops and total_params from
            state_dict."""
            return {
                k: v
                for k, v in state_dict.items()
                if not ('total_ops' in k or 'total_params' in k)
            }

        if self.anchornet is not None:
            anchor_state = filter_profiling_keys(checkpoint['anchor'])
            self.anchornet.load_state_dict(anchor_state)
            self.anchornet.eval()

        local_state = filter_profiling_keys(checkpoint['local'])
        self.localnet.load_state_dict(local_state)
        self.localnet.eval()

        # Load saved anchors if available
        if 'gamma' in checkpoint and 'beta' in checkpoint:
            self.anchors['gamma'] = checkpoint['gamma']
            self.anchors['beta'] = checkpoint['beta']

    def _preprocess_input(self, rgb, depth):
        """Preprocess RGB-D input following demo.py exactly.

        Args:
            rgb: (H, W, 3) numpy array
            depth: (H, W) numpy array

        Returns:
            x: (1, 4, input_w, input_h) model input in (W, H) format like demo.py
            rgbd: (6, W, H) original resolution RGBD in (W, H) format
            ori_rgb: (3, W, H) original RGB in (W, H) format
            ori_depth: (W, H) original depth in (W, H) format
        """
        # Convert to tensors - EXACTLY like demo.py
        if not isinstance(rgb, torch.Tensor):
            rgb = torch.from_numpy(rgb).float()
        if not isinstance(depth, torch.Tensor):
            depth = torch.from_numpy(depth).float()

        # Ensure correct device
        rgb = rgb.to(self.device)
        depth = depth.to(self.device)

        # demo.py processing:
        # ori_rgb = torch.from_numpy(ori_rgb).permute(2, 1, 0)[None]
        # ori_depth = torch.from_numpy(ori_depth).T[None]
        # This creates (C, W, H) format!
        if rgb.dim() == 3 and rgb.shape[2] == 3:
            # Input is (H, W, 3), convert to (1, 3, W, H)
            rgb = rgb.permute(2, 1, 0).unsqueeze(0)
        elif rgb.dim() == 3 and rgb.shape[0] == 3:
            # Input is (3, H, W), add batch dim -> (1, 3, H, W), then permute
            rgb = rgb.unsqueeze(0).permute(0, 1, 3, 2)  # (1, 3, W, H)

        if depth.dim() == 2:
            # Input is (H, W), .T makes it (W, H), [None] makes it (1, W, H)
            depth = depth.T.unsqueeze(0)

        # Store originals in (W, H) format like demo.py
        ori_rgb = rgb.squeeze(0)  # (3, W, H)
        ori_depth = depth.squeeze(0)  # (W, H)

        # Resize to input size - following demo.py exactly
        # demo.py: F.interpolate(ori_rgb, (input_w, input_h)) where input_w=640, input_h=360
        # ori_rgb is (1, 3, W=1280, H=720) in (N,C,W,H) format
        # F.interpolate with size=(640, 360) produces (N,C,W=640,H=360)
        input_h, input_w = self.params['input_h'], self.params['input_w']
        rgb_resized = F.interpolate(rgb, (input_w, input_h))
        depth_resized = F.interpolate(depth.unsqueeze(1), (input_w, input_h),
                                      mode='nearest').squeeze(1)

        # Normalize depth exactly like demo.py
        depth_norm = depth_resized / 1000.0
        depth_norm = torch.clip((depth_norm - depth_norm.mean()), -1, 1)

        # Create input tensor: concat([depth, rgb], dim=1)
        # depth: (1, input_h, input_w), rgb: (1, 3, input_h, input_w)
        x = torch.cat([depth_norm.unsqueeze(1), rgb_resized], 1)
        x = x.to(self.device, dtype=torch.float32)

        # Create RGBD map for patch extraction
        # Need xyz maps in (W, H) format
        xyz = self._depth_to_xyz_wh(ori_depth)  # (3, W, H)
        rgbd = torch.cat([ori_rgb, xyz], dim=0)  # (6, W, H)

        return x, rgbd, ori_rgb, ori_depth

    def _depth_to_xyz_wh(self, depth):
        """Convert depth map to XYZ coordinates (W, H format) like demo.py.

        Args:
            depth: (W, H) depth tensor

        Returns:
            xyz: (3, W, H) XYZ coordinates
        """
        fx, fy = self.intrinsics[0, 0], self.intrinsics[1, 1]
        cx, cy = self.intrinsics[0, 2], self.intrinsics[1, 2]

        W, H = depth.shape
        # For (W, H) format, x varies along dim 0, y varies along dim 1
        xmap, ymap = torch.meshgrid(torch.arange(W, device=self.device),
                                    torch.arange(H, device=self.device),
                                    indexing='ij')

        z = depth / 1000.0
        x = (xmap - cx) / fx * z
        y = (ymap - cy) / fy * z

        return torch.stack([x, y, z], dim=0)  # (3, W, H)

    def infer_from_rgbd_heatmap(self,
                                rgb,
                                depth,
                                return_2d=False):
        """Inference using heatmap-based 2D grasp detection.

        Args:
            rgb: RGB image (H, W, 3) numpy array or torch tensor
            depth: Depth image (H, W) numpy array or torch tensor
            return_2d: If True, also return 2D grasp centers

        Returns:
            GraspGroup: Detected 6-DoF grasps
            (optional) numpy.ndarray: 2D grasp centers (N, 2)
        """
        if self.anchornet is None:
            raise RuntimeError(
                'AnchorNet not initialized. Set use_anchornet=True.')

        with torch.no_grad():
            # Preprocess
            x, rgbd, _, ori_depth = self._preprocess_input(rgb, depth)

            # 2D prediction
            pred_2d, _ = self.anchornet(x)
            loc_map, cls_mask, theta_offset, depth_offset, width_offset = \
                anchor_output_process(*pred_2d, sigma=self.params['sigma'])

            # Detect 2D grasps
            rect_gg = detect_2d_grasp(loc_map,
                                      cls_mask,
                                      theta_offset,
                                      depth_offset,
                                      width_offset,
                                      ratio=self.params['ratio'],
                                      anchor_k=self.params['anchor_k'],
                                      anchor_w=self.params['hggd_anchor_w'],
                                      anchor_z=self.params['anchor_z'],
                                      mask_thre=self.params['heatmap_thres'],
                                      center_num=self.params['center_num'],
                                      grid_size=self.params['grid_size'],
                                      grasp_nms=self.params['grid_size'])

            if len(rect_gg) == 0:
                return GraspGroup()

            # Convert to 3D centers
            valid_local_centers, _ = center2dtopc(
                [rect_gg],
                self.params['center_num'],
                ori_depth[None],
                (self.params['input_w'], self.params['input_h']),
                append_random_center=False,
                is_training=False)

            if len(valid_local_centers[0]) == 0:
                return GraspGroup()

            # Extract patches and run local net
            local_patches = self._extract_patches(rgbd, rect_gg.centers,
                                                  valid_local_centers[0])

            _, pred, offset, theta_cls, theta_offset, width_reg = self.localnet(
                local_patches)

            theta_cls_np = theta_cls.sigmoid().clip(
                1e-6, 1 - 1e-6).detach().cpu().numpy().squeeze()
            theta_offset_np = theta_offset.clip(
                -0.5, 0.5).detach().cpu().numpy().squeeze()
            width_reg_np = width_reg.detach().cpu().numpy().squeeze()

            # Get theta and width
            thetas, widths_6d = get_thetas_widths(
                theta_cls_np,
                theta_offset_np,
                width_reg_np,
                anchor_w=self.params['anchor_w'],
                rotation_num=1)

            # Detect 6D grasps
            _, pred_6d_gg = detect_6d_grasp_multi(
                thetas,
                widths_6d,
                pred,
                offset,
                valid_local_centers,
                self.anchors,
                alpha=self.params['alpha'] * self.params['anchor_w'] / 60.0,
                k=self.params['local_k'])

            centers_2d = None
            if return_2d:
                centers_2d = rect_gg.centers.copy()

            if return_2d:
                return pred_6d_gg, centers_2d
            return pred_6d_gg

    def infer_from_rgbd_centers(self,
                                rgb,
                                depth,
                                centers,
                                return_2d=False):
        """Inference using provided 2D centers.

        Args:
            rgb: RGB image (H, W, 3) numpy array or torch tensor
            depth: Depth image (H, W) numpy array or torch tensor
            centers: 2D grasp centers (N, 2) numpy array
            return_2d: If True, also return 2D grasp centers

        Returns:
            GraspGroup: Detected 6-DoF grasps
            (optional) numpy.ndarray: 2D grasp centers (N, 2)
        """
        with torch.no_grad():
            # Preprocess
            _, rgbd, _, ori_depth = self._preprocess_input(rgb, depth)

            # Create RectGraspGroup from centers
            if isinstance(centers, torch.Tensor):
                centers = centers.cpu().numpy()

            rect_gg = RectGraspGroup(centers=centers,
                                     heights=np.full((len(centers), ), 25),
                                     depths=np.zeros((len(centers), )))

            # Convert to 3D centers
            valid_local_centers, _ = center2dtopc(
                [rect_gg],
                len(centers),
                ori_depth[None],
                (self.params['input_w'], self.params['input_h']),
                append_random_center=False,
                is_training=False)

            if len(valid_local_centers[0]) == 0:
                return GraspGroup()

            # Extract patches and run local net
            local_patches = self._extract_patches(rgbd, rect_gg.centers,
                                                  valid_local_centers[0])

            _, pred, offset, theta_cls, theta_offset, width_reg = self.localnet(
                local_patches)

            theta_cls_np = theta_cls.sigmoid().clip(
                1e-6, 1 - 1e-6).detach().cpu().numpy().squeeze()
            theta_offset_np = theta_offset.clip(
                -0.5, 0.5).detach().cpu().numpy().squeeze()
            width_reg_np = width_reg.detach().cpu().numpy().squeeze()

            # Handle single center case
            if theta_cls_np.ndim == 1:
                theta_cls_np = theta_cls_np[None, :]
                theta_offset_np = theta_offset_np[None, :]
                width_reg_np = width_reg_np[None, :]

            # Get theta and width
            thetas, widths_6d = get_thetas_widths(
                theta_cls_np,
                theta_offset_np,
                width_reg_np,
                anchor_w=self.params['anchor_w'],
                rotation_num=1)

            # Detect 6D grasps
            _, pred_6d_gg = detect_6d_grasp_multi(
                thetas,
                widths_6d,
                pred,
                offset,
                valid_local_centers,
                self.anchors,
                alpha=self.params['alpha'] * self.params['anchor_w'] / 60.0,
                k=self.params['local_k'])

            centers_2d = None
            if return_2d:
                centers_2d = centers.copy() if isinstance(
                    centers, np.ndarray) else centers.cpu().numpy()

            if return_2d:
                return pred_6d_gg, centers_2d
            return pred_6d_gg

    def postprocess(self,
                    pred_gg,
                    score_thresh=None,
                    nms_translation_thresh=None,
                    nms_rotation_thresh=None,
                    max_grasps=None,
                    scene_points=None):
        """Post-process raw grasp predictions.

        This is a separate step from inference so callers can control
        filtering, NMS, collision detection and top-k truncation.

        Args:
            pred_gg: Raw GraspGroup from infer_xxx methods.
            score_thresh: If provided, filter grasps with score > thresh.
            nms_translation_thresh: If provided, run NMS with this distance (m).
            nms_rotation_thresh: If provided, run NMS with this angle (rad).
            max_grasps: If provided, keep only top max_grasps after NMS.
            scene_points: Optional scene point cloud for collision detection.
                          If provided, collision detection is run before scoring.

        Returns:
            GraspGroup: Post-processed grasps.
        """
        if len(pred_gg) == 0:
            return GraspGroup()

        # Collision detection (before scoring so all candidates are checked)
        if scene_points is not None:
            if isinstance(scene_points, np.ndarray):
                scene_points = torch.from_numpy(scene_points).float().to(
                    self.device)
            pred_gg, _ = collision_detect(scene_points, pred_gg, mode='graspnet')

        # Score filter
        if score_thresh is not None and len(pred_gg) > 0:
            mask = pred_gg.scores > score_thresh
            pred_gg = pred_gg[mask]

        # NMS
        if (nms_translation_thresh is not None or
                nms_rotation_thresh is not None) and len(pred_gg) > 0:
            t_thresh = nms_translation_thresh if nms_translation_thresh is not None else 0.03
            r_thresh = nms_rotation_thresh if nms_rotation_thresh is not None else 30.0 / 180.0 * np.pi
            pred_gg = pred_gg.nms(translation_thresh=t_thresh,
                                  rotation_thresh=r_thresh)

        # Top-k truncation
        if max_grasps is not None and len(pred_gg) > max_grasps:
            top_indices = np.argsort(pred_gg.scores)[-max_grasps:][::-1]
            pred_gg = pred_gg[top_indices]

        return pred_gg

    def infer_from_rgbd_click(self, rgb, depth):
        """Inference using interactive click selection.

        Args:
            rgb: RGB image (H, W, 3) numpy array or torch tensor
            depth: Depth image (H, W) numpy array or torch tensor

        Returns:
            Tuple[GraspGroup, np.ndarray]: Detected grasps and selected centers
        """
        try:
            import cv2
        except ImportError:
            raise ImportError('opencv-python is required for click mode')

        # Preprocess for display
        if isinstance(rgb, torch.Tensor):
            rgb_display = rgb.cpu().numpy()
        else:
            rgb_display = rgb.copy()

        if rgb_display.shape[0] == 3:
            rgb_display = rgb_display.transpose(1, 2, 0)

        # Resize for display
        rgb_display = cv2.resize(rgb_display, (640, 360),
                                 interpolation=cv2.INTER_AREA)

        init_center = []
        grid_x = [0, 0, 0, 4, 4, 4, -4, -4, -4]
        grid_y = [0, 4, -4, 0, 4, -4, 0, 4, -4]
        window_name = 'Click to choose target (Press any key when done)'

        def on_mouse(event, x, y, _flags, _param):
            if event == cv2.EVENT_LBUTTONDOWN:
                init_center.append([x, y])
                for i in range(9):
                    init_center.append([x + grid_x[i], y + grid_y[i]])
                cv2.circle(rgb_display, (x, y), 7, (255, 0, 0), thickness=-1)
                cv2.imshow(window_name,
                           cv2.cvtColor(rgb_display, cv2.COLOR_RGB2BGR))
                print(f'Selected: ({x}, {y})')

        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window_name, on_mouse)
        cv2.imshow(window_name, cv2.cvtColor(rgb_display, cv2.COLOR_RGB2BGR))
        print(
            'Click on the image to select grasp centers. Press any key when done.'
        )
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        if len(init_center) == 0:
            print('No centers selected')
            return GraspGroup(), np.array([])

        init_center = np.array(init_center)
        print(f'Selected {len(init_center)} centers')

        # Click coordinates are already in the 640x360 display space.
        # infer_from_rgbd_centers expects centers in input image space
        # (i.e. the model's input_w x input_h resolution), so no scaling needed.

        # Run inference
        pred_gg = self.infer_from_rgbd_centers(rgb, depth, init_center)

        return pred_gg, init_center

    def _extract_patches(self, rgbd, centers_2d, valid_centers):
        """Extract local patches around grasp centers - aligned with demo.py.

        Args:
            rgbd: (6, W, H) RGBD tensor in (W, H) format from _preprocess_input
            centers_2d: (N, 2) centers in (u, v) coordinates (input image space)
            valid_centers: (N, 3) 3D centers

        Returns:
            local_patches: (N, patch_size, patch_size, 6) patches
        """
        patch_size = self.params['patch_size']
        _, W, H = rgbd.shape  # rgbd is (6, W, H)

        # Create grid for patch sampling - following demo.py exactly
        x = torch.linspace(0,
                           1,
                           patch_size,
                           device=self.device,
                           dtype=torch.float32)
        grid_x, grid_y = torch.meshgrid(x, x, indexing='ij')
        grid_idxs = torch.stack([grid_x, grid_y], -1) - 0.5  # centering

        # Scale centers from input image to original resolution
        ratio = W / self.params['input_w']  # assumes W/H = input_w/input_h
        centers_t = torch.from_numpy(centers_2d).float().to(self.device)
        centers_t = ratio * centers_t  # both coordinates scaled by same ratio

        # Calculate adaptive radius based on depth (following demo.py)
        fx = self.intrinsics[0, 0]
        radius = torch.full((len(centers_t), ), 0.10, device=self.device)
        radius *= 2 * fx / valid_centers[:, 2]  # in original image pixels
        radius *= self.params['anchor_w'] / 60.0

        # Expand grid for all centers: (N, patch_size, patch_size, 2)
        grid_idxs = grid_idxs[None].expand(len(centers_t), -1, -1, -1)
        grid_idxs = grid_idxs * radius[:, None, None, None]  # Scale by radius

        # Move grid to center positions - EXACTLY like demo.py
        # demo.py: grid_idxs + torch.flip(centers_t[:, None, None], [-1])
        # This flips [u, v] to [v, u] for grid_sample's [y, x] convention
        grid_idxs = grid_idxs + torch.flip(centers_t[:, None, None], [-1])

        # Normalize to [-1, 1] for grid_sample - EXACTLY like demo.py
        # demo.py: grid_idxs / torch.FloatTensor([(h - 1), (w - 1)]).cuda() * 2 - 1
        grid_idxs = grid_idxs / torch.tensor(
            [H - 1, W - 1], device=self.device).float() * 2 - 1

        # Sample patches using grid_sample - EXACTLY like demo.py
        # rgbd is (6, W, H), directly expand to (N, 6, W, H)
        # grid_sample will treat this as (N, C, H', W') where H'=W and W'=H
        rgbd_expanded = rgbd.unsqueeze(0).expand(len(centers_t), -1, -1,
                                                 -1)  # (N, 6, W, H)

        local_patches = F.grid_sample(
            rgbd_expanded, grid_idxs, mode='nearest', align_corners=False
        )  # (N, 6, W', H') = (N, 6, patch_size, patch_size)

        # Permute to (N, patch_size, patch_size, 6) matching demo.py convention
        # grid_sample output is (N, C, W_out, H_out), permute(0, 3, 2, 1) -> (N, H, W, C)
        local_patches = local_patches.permute(0, 3, 2,
                                              1).contiguous()  # (N, H, W, C)

        # Normalize to local coordinates (subtract center, scale) - following demo.py
        mask = (local_patches[..., -1:] > 0)  # valid depth mask
        patch_centers = valid_centers[:, None, None, :]  # (N, 1, 1, 3)
        patch_centers = patch_centers.expand(-1, patch_size, patch_size, -1)
        local_patches[..., 3:] -= mask * patch_centers
        local_patches[..., 3:] /= self.params['anchor_w'] / 1e3

        return local_patches
