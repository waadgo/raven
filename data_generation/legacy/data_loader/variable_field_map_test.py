# -*- coding: utf-8 -*-
"""
Created on Sun Aug 21 13:52:30 2022

@author: walte
"""

import numpy as np
from get_varying_maps import get_var_map_conf as vmap
import torch
import torchvision
to_pil=torchvision.transforms.ToPILImage()


a = np.ones((448,256,256))
map1 = vmap(a)
map1 = torch.from_numpy(map1)
# map1 = map1*85
# map2 = 256*(map1 - map1.min())/(map1.max()-map1.min())
map2 = map1
sample = map2[:,:,150]
sample=to_pil(sample)
sample.show()


