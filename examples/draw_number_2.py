"""
Copyright (C) 2016 Travis DeWolf

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""

import argparse
import matplotlib
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--save", action="store_true", help="Save plot to file instead of displaying")
args = parser.parse_args()
if args.save:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from pathlib import Path

import pydmps
import pydmps.dmp_discrete

y_des = np.load(Path(__file__).parent / "2.npz")["arr_0"].T
y_des -= y_des[:, 0][:, None]

# test normal run
dmp = pydmps.dmp_discrete.DMPs_discrete(n_dmps=2, n_bfs=500, ay=np.ones(2) * 10.0)
y_track = []
dy_track = []
ddy_track = []

dmp.imitate_path(y_des=y_des, plot=False)
y_track, dy_track, ddy_track = dmp.rollout()
plt.figure(1, figsize=(6, 6))

plt.plot(y_track[:, 0], y_track[:, 1], "b", lw=2)
plt.title("DMP system - draw number 2")

plt.axis("equal")
plt.xlim([-2, 2])
plt.ylim([-2, 2])
if args.save:
    import os
    os.makedirs("results", exist_ok=True)
    path = "results/draw_number_2.png"
    plt.savefig(path)
    print(f"Saved: {path}")
else:
    plt.show()
