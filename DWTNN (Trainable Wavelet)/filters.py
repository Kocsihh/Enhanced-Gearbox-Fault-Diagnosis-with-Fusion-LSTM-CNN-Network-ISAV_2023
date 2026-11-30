import torch
import math

def filt6(params, dtype=torch.float64, device = None):
    """
    Length-6 orthogonal scaling filter as a function of 2 angles.

    Args:
        theta1 (float): First angle.
        theta2 (float): Second angle.

    Returns:
        Lo_D (torch.Tensor): Decomposition low-pass filter.
        Hi_D (torch.Tensor): Decomposition high-pass filter.
        Lo_R (torch.Tensor): Reconstruction low-pass filter.
        Hi_R (torch.Tensor): Reconstruction high-pass filter.

    Example usage:
        To get db3 filter coefficients set
        theta1 = 1.35980373244182
        theta2 = -0.78210638474440
        Lo_D, Hi_D, Lo_R, Hi_R = filt6(theta1, theta2)

    """
    L = 6
    sqrt2 = torch.sqrt(torch.tensor(2.0, device=params.device, dtype=params.dtype))
    theta1 = params[0]
    theta2 = params[1]
    h = []
    g = []

    # h filter coefficients
    #i = 0, 1
    h0 = ((1 + torch.cos(theta1) + torch.sin(theta1)) *
          (1 - torch.cos(theta2) - torch.sin(theta2)) +
          (+ 2 * torch.sin(theta2) * torch.cos(theta1))) / (4 * sqrt2)
    h1 = ((1 - torch.cos(theta1) + torch.sin(theta1)) *
          (1 + torch.cos(theta2) - torch.sin(theta2)) +
          (- 2 * torch.sin(theta2) * torch.cos(theta1))) / (4 * sqrt2)


    # i = 2, 3
    h2 = (1 + torch.cos(theta1 - theta2) +
          + torch.sin(theta1 - theta2)) / (2 * sqrt2)
    h3 = (1 + torch.cos(theta1 - theta2) +
          - torch.sin(theta1 - theta2)) / (2 * sqrt2)

    # i = 4, 5
    inv_sqrt2 = 1 / sqrt2
    h4 = inv_sqrt2 - h0 - h2
    h5 = inv_sqrt2 - h1 - h3

    h = torch.stack([h0, h1, h2, h3, h4, h5], dim=0)

    # g filter coefficients
    signs = torch.tensor([1, -1, 1, -1, 1, -1], device=h.device, dtype=h.dtype)
    g = signs * torch.flip(h, dims=[0])

    Lo_R = h
    Hi_R = g
    Lo_D = torch.flip(h, dims=[0])
    Hi_D = torch.flip(g, dims=[0])
    return Lo_D, Hi_D, Lo_R, Hi_R

def filt8(params, dtype=torch.float64, device=None):
    """
    Length-8 orthogonal scaling filter as a function of 3 angles.
    Ivan Selesnick, 1997 (PyTorch version)

    Args:
        params (torch.Tensor): The 3 angles (t0, t1, t2).

    Example usage:
        To get db4 filter coefficients set
        params = torch.tensor([-1.8825623901999913, 2.4602217086529636, 0.2537065376502418])
    """
    L = 8
    t0, t1, t2 = params[0], params[1], params[2]
    h = torch.zeros(L, dtype=params.dtype, device=params.device)
    g = torch.zeros(L, dtype=params.dtype, device=params.device)

    t3 = 0.25 * torch.pi - t0 - t1 - t2

    h[0] = torch.cos(t3)*torch.cos(t2)*torch.cos(t1)*torch.cos(t0)
    h[1] = torch.cos(t3)*torch.cos(t2)*torch.cos(t1)*torch.sin(t0)
    h[2] = (-torch.cos(t3)*torch.cos(t2)*torch.sin(t1)*torch.sin(t0)
            - torch.cos(t3)*torch.sin(t2)*torch.sin(t1)*torch.cos(t0)
            - torch.sin(t3)*torch.sin(t2)*torch.cos(t1)*torch.cos(t0))
    h[3] = (torch.cos(t3)*torch.cos(t2)*torch.sin(t1)*torch.cos(t0)
            - torch.cos(t3)*torch.sin(t2)*torch.sin(t1)*torch.sin(t0)
            - torch.sin(t3)*torch.sin(t2)*torch.cos(t1)*torch.sin(t0))
    h[4] = (-torch.cos(t3)*torch.sin(t2)*torch.cos(t1)*torch.sin(t0)
            + torch.sin(t3)*torch.sin(t2)*torch.sin(t1)*torch.sin(t0)
            - torch.sin(t3)*torch.cos(t2)*torch.sin(t1)*torch.cos(t0))
    h[5] = (torch.cos(t3)*torch.sin(t2)*torch.cos(t1)*torch.cos(t0)
            - torch.sin(t3)*torch.sin(t2)*torch.sin(t1)*torch.cos(t0)
            - torch.sin(t3)*torch.cos(t2)*torch.sin(t1)*torch.sin(t0))
    h[6] = -torch.sin(t3)*torch.cos(t2)*torch.cos(t1)*torch.sin(t0)
    h[7] =  torch.sin(t3)*torch.cos(t2)*torch.cos(t1)*torch.cos(t0)

    # Compute g
    for n in range(L):
        g[n] = (-1)**n * h[L-1-n]

    Lo_R = h
    Hi_R = g
    Lo_D = torch.flip(h, dims=[0])
    Hi_D = torch.flip(g, dims=[0])

    return Lo_D, Hi_D, Lo_R, Hi_R


def filt10(params, dtype=torch.float64, device=None):
    """
    Length-10 orthogonal scaling filter as a function of 4 angles.
    Ivan Selesnick, 1997

    Args:
        params (torch.Tensor): The 4 angles (t0, t1, t2, t3).

    Example usage:
        To get db5 filter coefficients set
        params = torch.tensor([-1.8299776713826026, -0.8163694483859015,
                               0.40172603531971185, -3.2739979942682202])
    """

    L = 10
    t0, t1, t2, t3 = params[0], params[1], params[2], params[3]
    h = torch.zeros(L, dtype=params.dtype, device=params.device)
    g = torch.zeros(L, dtype=params.dtype, device=params.device)

    t4 = 0.25 * torch.pi - t0 - t1 - t2 - t3

    h[0] = torch.cos(t4)*torch.cos(t3)*torch.cos(t2)*torch.cos(t1)*torch.cos(t0)
    h[1] = torch.cos(t4)*torch.cos(t3)*torch.cos(t2)*torch.cos(t1)*torch.sin(t0)
    h[2] = (-torch.cos(t4)*torch.cos(t3)*torch.cos(t2)*torch.sin(t1)*torch.sin(t0)
            - torch.cos(t4)*torch.cos(t3)*torch.sin(t2)*torch.sin(t1)*torch.cos(t0)
            - torch.cos(t4)*torch.sin(t3)*torch.sin(t2)*torch.cos(t1)*torch.cos(t0)
            - torch.sin(t4)*torch.sin(t3)*torch.cos(t2)*torch.cos(t1)*torch.cos(t0))
    h[3] = (torch.cos(t4)*torch.cos(t3)*torch.cos(t2)*torch.sin(t1)*torch.cos(t0)
            - torch.cos(t4)*torch.cos(t3)*torch.sin(t2)*torch.sin(t1)*torch.sin(t0)
            - torch.cos(t4)*torch.sin(t3)*torch.sin(t2)*torch.cos(t1)*torch.sin(t0)
            - torch.sin(t4)*torch.sin(t3)*torch.cos(t2)*torch.cos(t1)*torch.sin(t0))
    h[4] = (-torch.cos(t4)*torch.cos(t3)*torch.sin(t2)*torch.cos(t1)*torch.sin(t0)
            + torch.cos(t4)*torch.sin(t3)*torch.sin(t2)*torch.sin(t1)*torch.sin(t0)
            - torch.cos(t4)*torch.sin(t3)*torch.cos(t2)*torch.sin(t1)*torch.cos(t0)
            + torch.sin(t4)*torch.sin(t3)*torch.cos(t2)*torch.sin(t1)*torch.sin(t0)
            + torch.sin(t4)*torch.sin(t3)*torch.sin(t2)*torch.sin(t1)*torch.cos(t0)
            - torch.sin(t4)*torch.cos(t3)*torch.sin(t2)*torch.cos(t1)*torch.cos(t0))
    h[5] = (torch.cos(t4)*torch.cos(t3)*torch.sin(t2)*torch.cos(t1)*torch.cos(t0)
            - torch.cos(t4)*torch.sin(t3)*torch.sin(t2)*torch.sin(t1)*torch.cos(t0)
            - torch.cos(t4)*torch.sin(t3)*torch.cos(t2)*torch.sin(t1)*torch.sin(t0)
            - torch.sin(t4)*torch.sin(t3)*torch.cos(t2)*torch.sin(t1)*torch.cos(t0)
            + torch.sin(t4)*torch.sin(t3)*torch.sin(t2)*torch.sin(t1)*torch.sin(t0)
            - torch.sin(t4)*torch.cos(t3)*torch.sin(t2)*torch.cos(t1)*torch.sin(t0))
    h[6] = (-torch.cos(t4)*torch.sin(t3)*torch.cos(t2)*torch.cos(t1)*torch.sin(t0)
            + torch.sin(t4)*torch.sin(t3)*torch.sin(t2)*torch.cos(t1)*torch.sin(t0)
            + torch.sin(t4)*torch.cos(t3)*torch.sin(t2)*torch.sin(t1)*torch.sin(t0)
            - torch.sin(t4)*torch.cos(t3)*torch.cos(t2)*torch.sin(t1)*torch.cos(t0))
    h[7] = (torch.cos(t4)*torch.sin(t3)*torch.cos(t2)*torch.cos(t1)*torch.cos(t0)
            - torch.sin(t4)*torch.sin(t3)*torch.sin(t2)*torch.cos(t1)*torch.cos(t0)
            - torch.sin(t4)*torch.cos(t3)*torch.sin(t2)*torch.sin(t1)*torch.cos(t0)
            - torch.sin(t4)*torch.cos(t3)*torch.cos(t2)*torch.sin(t1)*torch.sin(t0))
    h[8] = -torch.sin(t4)*torch.cos(t3)*torch.cos(t2)*torch.cos(t1)*torch.sin(t0)
    h[9] =  torch.sin(t4)*torch.cos(t3)*torch.cos(t2)*torch.cos(t1)*torch.cos(t0)

    # Compute g
    for n in range(L):
        g[n] = (-1)**n * h[L-1-n]

    Lo_R = h
    Hi_R = g
    Lo_D = torch.flip(h, dims=[0])
    Hi_D = torch.flip(g, dims=[0])

    return Lo_D, Hi_D, Lo_R, Hi_R
