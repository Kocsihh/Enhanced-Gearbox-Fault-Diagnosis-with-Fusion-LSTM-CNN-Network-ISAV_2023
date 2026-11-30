import torch
import math
import filters as flt
import pywt
import ptwt
import matplotlib.pyplot as plt
from sample_data import ecg as data3

theta1 = torch.tensor(1.35980373244182)
theta2 = torch.tensor(-0.78210638474440)
Lo_D, Hi_D, Lo_R, Hi_R = flt.filt6(torch.tensor([theta1, theta2]), dtype=torch.float32)
Lo_D8, Hi_D8, Lo_R8, Hi_R8 = flt.filt8(torch.tensor([theta1, theta2, 1.0]), dtype=torch.float32)

wavelet1 = pywt.Wavelet('db3')
wavelet2 = pywt.Wavelet(name='parwav6', filter_bank=[Lo_D.tolist(), Hi_D.tolist(), Lo_R.tolist(), Hi_R.tolist()])
wavelet3 = (Lo_D, Hi_D, Lo_R, Hi_R)
wavelet4 = (Lo_D8, Hi_D8, Lo_R8, Hi_R8)

#Lo_D[1]=Lo_D[1]+1e-1
#print(wavelet3.wavelet_loss())

#torch.testing.assert_close(wavelet1.dec_hi,wavelet2.dec_hi)
#torch.testing.assert_close(wavelet1.dec_lo,wavelet2.dec_hi)
#torch.testing.assert_close(wavelet1.rec_hi,wavelet2.dec_hi)
#torch.testing.assert_close(wavelet1.rec_lo,wavelet2.dec_hi)

data = torch.tensor(data3, dtype=torch.float32)
c1  = ptwt.wavedec(data, wavelet1, level=3)
c2  = ptwt.wavedec(data, wavelet2, level=3)
c3  = ptwt.wavedec(data, wavelet3, level=3)
c4  = ptwt.wavedec(data, wavelet4, level=3)

for i in range(1,len(c1)): c1[i]=torch.zeros(c1[i].size())
for i in range(1,len(c4)): c4[i]=torch.zeros(c4[i].size())
aprx3 = ptwt.waverec(c1, wavelet3)
aprx4 = ptwt.waverec(c4, wavelet4)

plt.figure(figsize=(10, 6))
plt.plot(data,color="black",linewidth=2)
plt.plot(aprx3.detach(),color="red",linewidth=2)
plt.plot(aprx4.detach(),color="blue",linewidth=2)
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(c1[0],color="red",linewidth=2)
plt.plot(c2[0],color="blue",linewidth=2, linestyle = 'dotted')
plt.show()