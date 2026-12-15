Example of application of Pysammos to a granular pile simulated with [YADE](https://yade-dem.org). The pile is poured on a rough base, left to come to rest, and then fed from below through a central conduit, like a small volcano. The example shows how to write YADE data that Pysammos reads directly, with the fixed particles of the base, of the conduit wall and of the piston treated as a boundary.

- 2D or 3D
- spherical particles
- polydisperse (narrow size distribution)
- with or without cohesion
- fixed particles as a boundary
- no fluid
- data analysis in Python

The DEM data are not provided: they are made by `yade_pile.py` (YADE 2023.02a or later).

## 1. DEM simulation in YADE

```
yade -n -x -j 8 yade_pile.py 2 0
```

writes the dumps of a 2D pile without cohesion to `YADE_data/pile2d_bo0/` (about 2 hours on 8 threads). The two arguments are the dimension (2 or 3) and the Bond number Bo = F_c / (m g) of the bonds between grains: `yade_pile.py 2 5` gives a cohesive 2D pile, `yade_pile.py 3 0` a 3D pile (about 4 hours on 16 threads). Dump 0 is the static pile (99 % of the grains slower than 0.1 mm/s and the base carrying the weight of the grains to 0.5 %); the next dumps are 0.1 s apart while the piston pushes the conduit grains into the pile, and the last one is written 0.5 s after the piston stops.

The functions `write_dump` and `dump` of `yade_pile.py` can be copied into any YADE script. They write the particles (`particles.NNNN.dump`) and the contacts (`contacts.NNNN.dump`) in the LAMMPS dump format: the force on particle `id1` from particle `id2`, the contact point, and a column `v_fixed` that marks the fixed particles. They also check that the written contacts give back the force and the torque that YADE applies to every grain.

## 2. Coarse graining

```
python compute_CG.py
```

(or `compute_CG.ipynb`, step by step) coarse-grains dumps 0 to 48 of `YADE_data/pile2d_bo0/` on the vertical plane x-y (`config.ini`), with the Lucy kernel and c = 1.5 d43, and writes the fields to `PysammosCG/pile2d_bo0/`. For another run, change the paths and the time steps in `config.ini`: the 3D pile has dumps 0 to 40 before the last one (`tf = 40`), its grid limits are about `x_min = -0.08`, `x_max = 0.08`, `y_min = 0.0`, `y_max = 0.07`, and `z_transect = 0.0` gives its axial section.

## 3. Visualisation

`visualisation_yade_pile.ipynb` plots the friction coefficient μ = τ/p of the coarse-grained stress, with the coarse-grained velocity, in the static pile and while it is fed from below. The stress holds all the contributions: the normal and tangential contact forces, the tensile ones of the bonds, and the kinetic stress of the velocity fluctuations. For another run, change the paths at the top of the notebook, and set `DIM = 3` for a 3D pile.

Example contributed by E. C. P. Breard.
