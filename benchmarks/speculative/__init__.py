ASSETS = [
  {
    "source": "https://github.com/google-deepmind/mujoco.git",
    "ref": "640ad090bf739e1d8688a55ae111906f4d3b64f4",
  }
]

BENCHMARKS = [
  {
    "name": "speculative_newton",
    "mjcf": "newton.xml",
    "nworld": 8192,
    "nconmax": 16,
    "njmax": 64,
    # TODO(team): Remove once float32 Newton Cholesky handles friction=0 with pyramidal cones.
    "override": "opt.cone=elliptic",
    "assets": [(ASSETS[0], "model/speculative")],
  },
  {
    "name": "speculative_chain",
    "mjcf": "chain.xml",
    "nworld": 8192,
    "nconmax": 64,
    "njmax": 64,
    "assets": [(ASSETS[0], "model/speculative")],
  },
  {
    "name": "speculative_flipper",
    "mjcf": "flipper.xml",
    "nworld": 8192,
    "nstep": 200,
    "nconmax": 16,
    "njmax": 64,
    "assets": [(ASSETS[0], "model/speculative")],
  },
]
