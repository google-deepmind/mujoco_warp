ASSETS = [
  {
    "source": "https://github.com/google-deepmind/mujoco.git",
    "ref": "56548fb170e0c1cc9d3837e77e4e300b4be29205",
  }
]

BENCHMARKS = [
  {
    "name": "ipc_bag",
    "mjcf": "bag.xml",
    "nworld": 64,
    "nstep": 500,
    "nconmax": 12288,
    "nccdmax": 12288,
    "njmax": 2048,
    "replay": "bag.npz",
    "assets": [(ASSETS[0], "model/flex")],
  },
  {
    "name": "ipc_bag_hoop",
    "mjcf": "bag_hoop.xml",
    "nworld": 64,
    "nstep": 500,
    "nconmax": 8192,
    "nccdmax": 8192,
    "njmax": 3072,
    "replay": "bag_hoop.npz",
    "assets": [(ASSETS[0], "model/flex")],
  },
  # TODO(team): Add ipc_knot (model/flex/knot.xml) once 1D flex IPC is supported.
]
