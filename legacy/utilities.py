import numpy as np
import datetime


def now():
    return str(datetime.datetime.now()).split('.')[0]


def symlog(x):
    return np.sign(x) * (np.log(np.abs(x)) + 1)


def symexp(x):
    return np.sign(x) * (np.exp(np.abs(x)) - 1)
