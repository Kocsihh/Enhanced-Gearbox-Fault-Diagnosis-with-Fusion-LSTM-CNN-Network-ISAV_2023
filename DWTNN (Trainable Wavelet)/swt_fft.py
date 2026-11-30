import math

import torch

from src.DWTNN.swt import ParametrizedSWT


class FFTParametrizedSWT(ParametrizedSWT):
    """
    ParametrizedSWT computed with the FFT instead of ptwt's a trous convolutions.

    With periodic boundaries, every subband of the SWT is a circular convolution of the signal
    with an equivalent filter. The analysis is therefore one rfft, a multiplication with the
    frequency responses of the J+1 subband filters and one irfft. The synthesis is the exact
    adjoint, multiplying with the complex conjugate responses. The filters, the subband order
    [A_J, D_J, ..., D_1], the normalization (W^T W = I) and the time alignment are those of
    ParametrizedSWT (ptwt), so both give the same coefficients. Exact for any signal length.

    Shapes:
        x : signals      [..., n]
        c : coefficients [..., level + 1, n], subbands ordered [A_J, D_J, ..., D_1]
    """

    def responses(self, n, dtype):
        """Frequency responses of the subband filters on the rfft bins, [level + 1, n // 2 + 1]."""
        Lo_D, Hi_D, _, _ = self.filters()               # analysis filters, scaled by 1/sqrt(2)
        L = self.filter_length
        device = Lo_D.device
        # ptwt computes conv1d (a correlation) with the flipped filters and a circular left padding
        # of dilation * (L/2 - 1) samples: y[t] = sum_k w[k] x[(t - padl + k * dilation) mod n]
        weights = torch.flip(torch.stack([Lo_D, Hi_D]), dims=[-1]).to(torch.complex128)   # [2, L]
        bins = torch.arange(n // 2 + 1, device=device, dtype=torch.float64)
        taps = torch.arange(L, device=device, dtype=torch.float64)

        lowpass = torch.ones(n // 2 + 1, device=device, dtype=torch.complex128)
        details = []
        for j in range(self.level):
            dilation = 2 ** j
            shift = taps * dilation - dilation * (L // 2 - 1)                         # [L]
            phases = torch.exp(2j * math.pi * torch.outer(bins, shift) / n)           # [bins, L]
            lo, hi = (phases @ weights.T).unbind(dim=-1)                              # per-level responses
            details.append(lowpass * hi)
            lowpass = lowpass * lo

        complex_dtype = torch.complex64 if dtype == torch.float32 else torch.complex128
        return torch.stack([lowpass] + details[::-1]).to(complex_dtype)

    def analysis(self, x):
        """c = W x"""
        n = x.shape[-1]
        X = torch.fft.rfft(x, dim=-1)
        return torch.fft.irfft(X.unsqueeze(-2) * self.responses(n, x.dtype), n=n, dim=-1)

    def synthesis(self, c):
        """x = W^T c (exact adjoint of analysis, equal to its inverse since W^T W = I)"""
        n = c.shape[-1]
        C = torch.fft.rfft(c, dim=-1)
        return torch.fft.irfft(torch.sum(C * self.responses(n, c.dtype).conj(), dim=-2), n=n, dim=-1)
