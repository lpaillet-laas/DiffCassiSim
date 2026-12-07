from opticalglass.glassfactory import get_glass_catalog

import numpy as np
import matplotlib.pyplot as plt

import pandas as pd

import torch

def get_catalog_glass_infos(catalog, device="cpu"):
    glass_pd = get_glass_catalog(catalog)
    list_of_glasses = glass_pd.df.iloc[:, 0].index.tolist()

    tuple_glass_data = glass_pd.glass_map_data("d")

    nd = tuple_glass_data[0][:]
    vd = tuple_glass_data[1][:]
    nd_values = torch.tensor(nd, device=device)
    vd_values = torch.tensor(vd, device=device)

    return list_of_glasses, nd_values, vd_values

def create_catalog(names):
    default_catalog = [('Default', 'vacuum'),
                       ('Default', 'air'),
                       ('Default', 'occluder'),
                       ('Default', 'f2'),
                       ('Default', 'f15'),
                       ('Default', 'uvfs'),
                       ('Default', 'bk10'),
                       ('Default', 'n-baf10'),
                       ('Default', 'n-bk7'),
                       ('Default', 'n-sf1'),
                       ('Default', 'n-sf2'),
                       ('Default', 'n-sf4'),
                       ('Default', 'n-sf5'),
                       ('Default', 'n-sf6'),
                       ('Default', 'n-sf6ht'),
                       ('Default', 'n-sf8'),
                       ('Default', 'n-sf10'),
                       ('Default', 'n-sf11'),
                       ('Default', 'sf1'),
                       ('Default', 'sf2'),
                       ('Default', 'sf4'),
                       ('Default', 'sf5'),
                       ('Default', 'sf6'),
                       ('Default', 'sf18'),
                       ('Default', 'sf10'),
                       ('Default', 'baf10'),
                       ('Default', 'sk1'),
                       ('Default', 'sk16'),
                       ('Default', 'ssk4'),
                       ('Default', 'b270'),
                       ('Default', 's-nph1'),
                       ('Default', 'd-k59'),
                       ('Default', 'flint'),
                       ('Default', 'pmma'),
                       ('Default', 'polycarb'),
                       ('Default', 'n-sk2'),
                       ('Default', 'h-zk9b'),
                       ('Default', 'h-qk3l'),
                       ('Default', 'h-zlaf66'),
                       ('Default', 'h-zf11'),
                       ('Default', 'h-lak53b'),
                       ('Default', 'h-zlaf50e'),
                       ('Default', 'h-zf52'),
                       ('Default', 'noa61'),
                       ('Default', 'h-zf13gt'),
                       ('Default', 'h-lak4l'),
                       ('Default', 'zf7'),
                       ('Default', 'h-lak52'),
                       ('Default', 'h-zf62'),
                       ('Default', 'h-zlaf90'),
                       ('Default', 'h-zk10l'),
                       ('Default', 'zf4')]
    catalog = default_catalog
    for name in names:
        list_of_glasses, _, _ = get_catalog_glass_infos(name)
        for key in list_of_glasses:
            catalog.append((name, key))
    
    return catalog

if __name__ == '__main__':
    names = ['CDGM', 'Hikari', 'Hoya', 'Ohara', 'Schott', 'Sumita']
    print(create_catalog(names))
    