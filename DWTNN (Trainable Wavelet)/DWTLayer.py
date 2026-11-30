#   (C) Péter Kovács
#       Eötvös Loránd University,
#       Department of Numerical Analysis
#       E-mail: kovika@inf.elte.hu
##  Last modified: 28.05.2024

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import Function
import pywt
import ptwt
from par_ort_wavelets.filters import *
from matplotlib import pyplot as plt

class dwt_layer(nn.Module):
    """Basic DWT layer class.
    All wavelet coefficients (approx/detail) are forwarded to the subsequent layers.

        Input
        ----------
        n_in_out: int
            Input and Output dimension of the DWT layer.
        filterlength: int
            Length of the mother wavelet filter.
        level: int
            The maximum decomposition level.
        device: torch.device. Default: None.
            The desired device of the returned tensor(s).
        init: a list of values to initialize the DWT layer.
        """

    def __init__(self, in_channels, out_channels, kernel_size = 6, level = 1, dwt_type = 'swt', dtype=torch.float, device=None, init=None):
        super().__init__()
        self.device = device
        self.dtype = dtype
        self.wavelet_filter_length = kernel_size
        self.level = level
        self.dwt_type = dwt_type
        self.in_channels = in_channels
        self.out_channels = out_channels
        #self.conv1 = nn.LazyConv1d(out_channels, kernel_size=1)

        if 6 == kernel_size:
            self.wavfilt = lambda params: filt6(params, dtype=self.dtype, device=self.device)
        elif 8 == kernel_size:
            self.wavfilt = lambda params: filt8(params, dtype=self.dtype, device=self.device)
        elif 10 == kernel_size:
            self.wavfilt = lambda params: filt10(params, dtype=self.dtype, device=self.device)
        else:
            raise Exception('Wrong filter length (6 ,8, 10).')

        if 'swt' == self.dwt_type:
            #TODO: add norm=True for energy preseravation
            self.dwt = lambda data, custom_wavelet: ptwt.swt(data, custom_wavelet, level=self.level)
            self.wavelet_channels = self.level + 1
        elif 'dwt' == self.dwt_type:
            self.dwt = lambda data, custom_wavelet: ptwt.wavedec(data, custom_wavelet, level=self.level, mode='zero')
            self.wavelet_channels = 2
        elif 'wpt' == self.dwt_type:
            self.dwt = lambda data, custom_wavelet: ptwt.WaveletPacket(data, custom_wavelet, maxlevel=self.level, mode='zero')
            self.wavelet_channels = 2 ** self.level
        else:
            raise Exception('Wrong wavelet transform type (swt, dwt, wpt).')

        n_params = self.wavelet_filter_length // 2 - 1

        # weight shape: (out_channels, in_channels, n_params)
        if init is None:
            if n_params == 2:
                base_init = torch.tensor([1.35980373244182, -0.78210638474440], dtype=torch.float32)
                init = base_init.view(1, 1, -1).repeat(out_channels, in_channels, 1)
            else:
                init = torch.rand(out_channels, in_channels, n_params)

        # Optional sanity check
        expected_shape = (out_channels, in_channels, n_params)
        if tuple(init.shape) != expected_shape:
            raise ValueError(f"init must have shape {expected_shape}, got {tuple(init.shape)}")

        self.weight = nn.Parameter(init)


    def forward(self, input):
        batch_size = input.size(0)
        device = input.device

        output_coeffs = []

        for out_ch in range(self.out_channels):
            coeffs_out = None

            for in_ch in range(self.in_channels):
                Lo_D, Hi_D, Lo_R, Hi_R = self.wavfilt(self.weight[out_ch, in_ch, :])
                # ptwt accepts a plain tuple of filters, which keeps the gradient path to the weights
                custom_wavelet = (Lo_D, Hi_D, Lo_R, Hi_R)

                dwt_out = self.dwt(input[:, in_ch, :], custom_wavelet)

                if self.dwt_type == "wpt":
                    current_coeffs = [dwt_out[node] for node in dwt_out.get_level(self.level, "freq")]
                else:
                    current_coeffs = dwt_out

                if coeffs_out is None:
                    coeffs_out = current_coeffs
                else:
                    coeffs_out = [a + b for a, b in zip(coeffs_out, current_coeffs)]

            output_coeffs.append(coeffs_out)

        # Reorganize so output has channel dimension
        # output_coeffs is:
        #   length = out_channels
        #   each element = list of coefficient tensors
        #
        # We want:
        #   list of coefficient tensors
        #   each tensor shape = (batch_size, out_channels, ...)
        n_coeffs = len(output_coeffs[0])
        coeffs = []

        for k in range(n_coeffs):
            coeff_k = torch.stack([output_coeffs[out_ch][k] for out_ch in range(self.out_channels)], dim=1)
            coeffs.append(coeff_k)

        return coeffs

class ResidualDWT_block(nn.Module):  # @save
    """The Residual block of ResNet models."""

    def __init__(self, num_channels, level, filterlength, dwt_type = 'dwt', use_1x1conv=False, strides=1):
        super().__init__()
        self.conv1 = nn.LazyConv1d(num_channels, kernel_size=1)
        self.dwt1 = dwt_layer(num_channels, num_channels, level, filterlength, dwt_type)
        self.bn1 = nn.LazyBatchNorm1d()
        self.bn2 = nn.LazyBatchNorm1d()


        if use_1x1conv:
            #self.conv3 = nn.LazyConv1d(level+1, kernel_size=1, stride=strides)
            self.dwt2 = dwt_layer(num_channels, num_channels, level, filterlength, dwt_type)
        else:
            self.conv3 = None

    def forward(self, X):
        Y = F.relu(self.bn1(self.conv1(X)))
        #Y = [torch.sum(dwtcoeff, 1, keepdim=True) for dwtcoeff in self.dwt1(Y)] # sum up the corresponding wavelet coefficients (approx, and details) along each channel input
        Y = self.bn2(self.dwt1(Y))
        #Y = self.bn2(torch.cat(Y, 1))
        if self.dwt2:
            #X = [torch.sum(dwtcoeff, 1, keepdim=True) for dwtcoeff in self.dwt2(X)]  # sum up the corresponding wavelet coefficients (approx, and details) along each channel input
            #X = self.bn2(torch.cat(X, 1))
            X_dwt = self.dwt2(X)

        Y += X_dwt
        return F.relu(Y)