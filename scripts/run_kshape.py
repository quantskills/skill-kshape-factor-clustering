#!/usr/bin/env python3
from functools import partial
from curve_runtime import run_curve
from temporal_methods import configure, fit_temporal

if __name__ == '__main__':
    run_curve('kshape', partial(fit_temporal, 'kshape'), partial(configure, 'kshape'), variable=False)
