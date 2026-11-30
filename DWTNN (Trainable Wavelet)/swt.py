import math

import ptwt
import torch
import torch.nn as nn

from src.DWTNN.filters import filt6, filt8, filt10


# filter generators for each supported filter length
FILTERS = {6: filt6, 8: filt8, 10: filt10}

# angles giving the Daubechies filters, in the convention of the corresponding filtN function
DAUBECHIES_ANGLES = {
    6: [1.35980373244182, -0.78210638474440],                                            # db3
    8: [-1.8825623901999913, 2.4602217086529636, 0.2537065376502418],                    # db4
    10: [-1.8299776713826026, -0.8163694483859015, 0.40172603531971185, -3.2739979942682202],  # db5
}


class ParametrizedSWT(nn.Module):
    """
    Multilevel stationary wavelet transform W(phi) with trainable orthogonal wavelet filters.

    The filters are generated from the angles phi by filt6/filt8/filt10, so orthogonality holds
    for any phi. The transform itself is computed by ptwt.swt / ptwt.iswt (periodic boundaries).
    The filters are scaled such that W is a Parseval tight frame, W^T W = I (pywt's norm=True),
    and ptwt.iswt is the exact adjoint W^T, hence also the exact (left) inverse of the analysis.

    Shapes:
        x : signals      [..., n]
        c : coefficients [..., level + 1, n], subbands ordered [A_J, D_J, ..., D_1]
    """

    def __init__(self, filter_length=6, level=7, init=None, dtype=torch.float64, device=None):
        """
        filter_length : length L of the wavelet filters (6, 8 or 10)
        level         : number of decomposition levels J
        init          : initial angles (L/2 - 1 values), defaults to the Daubechies wavelet of length L
        """
        super().__init__()
        if filter_length not in FILTERS:
            raise ValueError(f'Wrong filter length {filter_length}, supported: {sorted(FILTERS)}.')
        self.filter_length = filter_length
        self.level = level
        self.wavfilt = FILTERS[filter_length]

        if init is None:
            init = DAUBECHIES_ANGLES[filter_length]
        init = torch.as_tensor(init, dtype=dtype, device=device).clone()
        n_params = filter_length // 2 - 1
        if tuple(init.shape) != (n_params,):
            raise ValueError(f'init must have shape ({n_params},), got {tuple(init.shape)}')
        self.angles = nn.Parameter(init)

    def extra_repr(self):
        return f'filter_length={self.filter_length}, level={self.level}'

    @property
    def band_names(self):
        """Names of the subbands in coefficient order, e.g. ['A7', 'D7', ..., 'D1']."""
        return [f'A{self.level}'] + [f'D{j}' for j in range(self.level, 0, -1)]

    def band_mask(self, bands):
        """Boolean mask [level + 1] selecting the given subbands, e.g. band_mask(['A7', 'D7'])."""
        names = self.band_names
        unknown = set(bands) - set(names)
        if unknown:
            raise ValueError(f'Unknown subbands {sorted(unknown)}, available: {names}')
        return torch.tensor([name in bands for name in names], device=self.angles.device)

    def filters(self):
        """
        Filter bank (Lo_D, Hi_D, Lo_R, Hi_R) in the scaling used for ptwt.

        The analysis filters are scaled by 1/sqrt(2) (Parseval normalization). ptwt.iswt averages
        its two branches, so the reconstruction filters are scaled by sqrt(2) to make it the adjoint.
        A plain tuple of tensors keeps the autograd path to the angles (no ProductFilter needed).
        """
        Lo_D, Hi_D, Lo_R, Hi_R = self.wavfilt(self.angles)
        sqrt2 = math.sqrt(2)
        return Lo_D / sqrt2, Hi_D / sqrt2, Lo_R * sqrt2, Hi_R * sqrt2

    def min_length(self):
        """Shortest signal for which ptwt.iswt is exact (it breaks when its padding exceeds the signal)."""
        return 2 ** (self.level - 1) * self.filter_length // 2

    def _check_length(self, n):
        if n < self.min_length():
            raise ValueError(f'Signal length {n} too short for level {self.level} and filter length '
                             f'{self.filter_length}, needs at least {self.min_length()}.')

    def analysis(self, x):
        """c = W x"""
        self._check_length(x.shape[-1])
        return torch.stack(ptwt.swt(x, self.filters(), level=self.level), dim=-2)

    def synthesis(self, c):
        """x = W^T c (exact adjoint of analysis, equal to its inverse since W^T W = I)"""
        self._check_length(c.shape[-1])
        return ptwt.iswt(list(c.unbind(dim=-2)), self.filters())

    def forward(self, x):
        return self.analysis(x)
