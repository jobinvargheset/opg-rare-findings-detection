"""SPPF activations (cells x 512 channels) of the radiograph drawn in Fig. 4."""
import sys,numpy as np,make_maps as K,net_replica as N
net=N.load(K.R+"/runs/A2_r0_f4/best.pt"); c,_,_=N.canvas(K.image("51")); A=N.forward(net,c)[9][0].numpy(); print(A.shape); np.save(K.H+"/figdata/act.npy",A.reshape(A.shape[0],-1).T)
