"""Verify SI 4 plotting arrays against frozen full scene prediction chains."""
import numpy as np
from config import ROOT

def main():
    for site in ('Hesse', 'Castelporziano'):
        source = ROOT / 'data/predictions/scene_maps' / f'{site}.npz'
        plotted = ROOT / 'data/intermediate' / f'SI3_maps_{site}.npz'
        with np.load(source) as whole, np.load(plotted) as subset:
            for name in ('reference', 'prediction', 'mask', 'event'):
                assert np.array_equal(whole[name], subset[name], equal_nan=name in ('reference','prediction'))
            print(site, {name: subset[name].shape for name in ('reference','prediction','mask')})

if __name__ == '__main__':
    main()
