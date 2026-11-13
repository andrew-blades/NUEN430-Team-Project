import numpy as np
import scipy as sp
import cupy as cp
import cupyx.scipy.sparse as cpsp
import pprint 
#import logging
from materials.mgxs_data.rag_groups import e_edges
from materials.mgxs_data.mgxs_reader import *

mgxs_300_700 = mgxs_read(300, 700)

pprint.pprint(mgxs_300_700)