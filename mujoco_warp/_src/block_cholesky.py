# Copyright 2025 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

from functools import lru_cache

import warp as wp


@wp.func
def solve_search_sums(grad: float, solution: float):
  return wp.vec2(solution * solution, grad * solution)


@lru_cache(maxsize=None)
def create_newton_tile_func(tile_size: int, keep_opposite: bool = False):
  """Newton direction from H factored as one tile: search = -H^-1 grad, and solve_search_sums.

  H is the tile at row row0 of h; grad and search are at offset (the store drops the entries past
  search's end). keep_opposite: leave the factor's lower triangle as it is (Warp >= 1.21).
  """

  @wp.func
  def newton_tile(
    # In:
    h: wp.array2d[float],
    row0: int,
    grad: wp.array[float],
    offset: int,
    # Out:
    search_out: wp.array[float],
  ) -> wp.vec2:
    mat_tile = wp.tile_load(h, shape=(tile_size, tile_size), offset=(row0, 0))
    if wp.static(keep_opposite):
      # Zeroing the lower triangle costs an unrolled pass over the tile, which the megakernel
      # would also hoist out of its iterations and spill.
      wp.tile_cholesky_inplace(mat_tile, fill_mode="upper", zero_opposite=False)
    else:
      wp.tile_cholesky_inplace(mat_tile, fill_mode="upper")
    input_tile = wp.tile_load(grad, shape=tile_size, offset=offset)
    output_tile = wp.tile_cholesky_solve(mat_tile, input_tile, fill_mode="upper")
    wp.tile_store(search_out, wp.tile_map(wp.mul, output_tile, -1.0), offset=offset)
    return wp.tile_reduce(wp.add, wp.tile_map(solve_search_sums, input_tile, output_tile))[0]

  return newton_tile


@lru_cache(maxsize=None)
def _create_newton_decrement_func(matrix_size_static: int, vector_size_static: int):
  @wp.func
  def newton_decrement_func(
    # In:
    solution_tile: wp.tile[float, matrix_size_static, 1],
    b: wp.array2d[float],
    # Out:
    search_out: wp.array2d[float],
  ):
    grad_tile = wp.tile_load(b, shape=(vector_size_static, 1), offset=(0, 0), bounds_check=False)
    active_solution = wp.tile_view(solution_tile, shape=(vector_size_static, 1), offset=(0, 0))
    wp.tile_store(search_out, wp.tile_map(wp.mul, active_solution, -1.0), bounds_check=False)
    return wp.tile_reduce(wp.add, wp.tile_map(solve_search_sums, grad_tile, active_solution))[0]

  return newton_decrement_func


@lru_cache(maxsize=None)
def create_blocked_cholesky_factorize_solve_func(block_size: int, matrix_size_static: int, vector_size_static: int = 0):
  HAS_VECTOR_SIZE = vector_size_static > 0

  @wp.func
  def blocked_cholesky_factorize_solve_func(
    # In:
    A: wp.array2d[float],
    b: wp.array2d[float],
    matrix_size: int,
    # Out:
    U: wp.array2d[float],
    x: wp.array2d[float],
  ):
    """Block Cholesky factorization and solve while keeping the forward RHS live."""
    rhs_tile = wp.tile_load(b, shape=(matrix_size_static, 1), offset=(0, 0), storage="shared", bounds_check=False)

    for k in range(0, matrix_size, block_size):
      end = k + block_size
      rhs_view = wp.tile_view(rhs_tile, shape=(block_size, 1), offset=(k, 0))

      A_kk_tile = wp.tile_load(
        A, shape=(block_size, block_size), offset=(k, k), storage="shared", bounds_check=False, aligned=True
      )

      for j in range(0, k, block_size):
        U_block = wp.tile_load(
          U, shape=(block_size, block_size), offset=(j, k), storage="shared", bounds_check=False, aligned=True
        )
        wp.tile_matmul(wp.tile_transpose(U_block), U_block, A_kk_tile, alpha=-1.0)

        y_block = wp.tile_view(rhs_tile, shape=(block_size, 1), offset=(j, 0))
        wp.tile_matmul(wp.tile_transpose(U_block), y_block, rhs_view, alpha=-1.0)

      wp.tile_cholesky_inplace(A_kk_tile, fill_mode="upper")
      wp.tile_store(U, A_kk_tile, offset=(k, k), bounds_check=False, aligned=True)

      wp.tile_lower_solve_inplace(wp.tile_transpose(A_kk_tile), rhs_view)

      for i in range(end, matrix_size, block_size):
        A_ki_tile = wp.tile_load(
          A, shape=(block_size, block_size), offset=(k, i), storage="shared", bounds_check=False, aligned=True
        )

        for j in range(0, k, block_size):
          U_jk_tile = wp.tile_load(
            U, shape=(block_size, block_size), offset=(j, k), storage="shared", bounds_check=False, aligned=True
          )
          U_ji_tile = wp.tile_load(
            U, shape=(block_size, block_size), offset=(j, i), storage="shared", bounds_check=False, aligned=True
          )
          wp.tile_matmul(wp.tile_transpose(U_jk_tile), U_ji_tile, A_ki_tile, alpha=-1.0)

        wp.tile_lower_solve_inplace(wp.tile_transpose(A_kk_tile), A_ki_tile)
        wp.tile_store(U, A_ki_tile, offset=(k, i), bounds_check=False, aligned=True)

    for i in range(matrix_size - block_size, -1, -block_size):
      i_end = i + block_size
      tmp_tile = wp.tile_view(rhs_tile, shape=(block_size, 1), offset=(i, 0))
      for j in range(i_end, matrix_size, block_size):
        U_tile = wp.tile_load(
          U, shape=(block_size, block_size), offset=(i, j), storage="shared", bounds_check=False, aligned=True
        )
        x_tile = wp.tile_view(rhs_tile, shape=(block_size, 1), offset=(j, 0))
        wp.tile_matmul(U_tile, x_tile, tmp_tile, alpha=-1.0)

      U_tile = wp.tile_load(
        U, shape=(block_size, block_size), offset=(i, i), storage="shared", bounds_check=False, aligned=True
      )
      wp.tile_upper_solve_inplace(U_tile, tmp_tile)

    if wp.static(HAS_VECTOR_SIZE):
      active_solution = wp.tile_view(rhs_tile, shape=(vector_size_static, 1), offset=(0, 0))
      wp.tile_store(x, active_solution, offset=(0, 0), bounds_check=False)
    else:
      wp.tile_store(x, rhs_tile, offset=(0, 0), bounds_check=False)

  return blocked_cholesky_factorize_solve_func


@lru_cache(maxsize=None)
def _create_blocked_cholesky_augmented_factorize_solve_func(
  block_size: int,
  matrix_size_static: int,
  with_newton_decrement: bool,
  vector_size_static: int,
  pool_tile: int = 0,
):
  WITH_NEWTON_DECREMENT = with_newton_decrement
  POOL_TILE = pool_tile
  border_size = block_size - 1

  @wp.func
  def blocked_cholesky_augmented_factorize_solve_func(
    # In:
    A: wp.array2d[float],
    b: wp.array2d[float],
    matrix_size: int,
    # Out:
    U_out: wp.array2d[float],
    result_out: wp.array2d[float],
  ):
    """Factor A with b as an augmented border and reuse it as the forward solution.

    With pool_tile (a multiple of block_size), A holds the upper tiles of that size as rows: tile
    (i, j) of ntile per side at row (i * ntile + j) * pool_tile.
    """
    rhs_tile = wp.tile_zeros(shape=(matrix_size_static, 1), dtype=float, storage="shared")
    ntile = int(0)
    if wp.static(POOL_TILE > 0):
      ntile = (matrix_size + POOL_TILE - 1) // POOL_TILE

    for k in range(0, matrix_size, block_size):
      end = k + block_size
      input_rhs = wp.tile_load(b, shape=(block_size, 1), offset=(k, 0), storage="shared", bounds_check=False)
      a_kk = wp.vec2i(k, k)
      if wp.static(POOL_TILE > 0):
        a_kk = wp.vec2i((k // POOL_TILE) * (ntile + 1) * POOL_TILE + k % POOL_TILE, k % POOL_TILE)
      A_kk_tile = wp.tile_load(
        A, shape=(block_size, block_size), offset=(a_kk[0], a_kk[1]), storage="shared", bounds_check=False, aligned=True
      )
      input_diagonal_rhs = wp.tile_view(input_rhs, shape=(border_size, 1), offset=(0, 0))
      if end == matrix_size:
        wp.tile_assign(A_kk_tile, input_diagonal_rhs, offset=(0, border_size))
        # Keep the augmented rank-one correction below float32 precision.
        A_kk_tile[border_size, border_size] = 1.0e30

      for j in range(0, k, block_size):
        U_block = wp.tile_load(
          U_out, shape=(block_size, block_size), offset=(j, k), storage="shared", bounds_check=False, aligned=True
        )
        wp.tile_matmul(wp.tile_transpose(U_block), U_block, A_kk_tile, alpha=-1.0)

      wp.tile_cholesky_inplace(A_kk_tile, fill_mode="upper")
      diagonal_border = wp.tile_view(A_kk_tile, shape=(border_size, 1), offset=(0, border_size))
      if end == matrix_size:
        wp.tile_assign(rhs_tile, diagonal_border, offset=(k, 0))
      wp.tile_store(U_out, A_kk_tile, offset=(k, k), bounds_check=False, aligned=True)

      for i in range(end, matrix_size, block_size):
        a_ki = wp.vec2i(k, i)
        if wp.static(POOL_TILE > 0):
          a_ki = wp.vec2i(((k // POOL_TILE) * ntile + i // POOL_TILE) * POOL_TILE + k % POOL_TILE, i % POOL_TILE)
        A_ki_tile = wp.tile_load(
          A, shape=(block_size, block_size), offset=(a_ki[0], a_ki[1]), storage="shared", bounds_check=False, aligned=True
        )
        if i + block_size == matrix_size:
          wp.tile_assign(A_ki_tile, input_rhs, offset=(0, border_size))

        for j in range(0, k, block_size):
          U_jk_tile = wp.tile_load(
            U_out, shape=(block_size, block_size), offset=(j, k), storage="shared", bounds_check=False, aligned=True
          )
          U_ji_tile = wp.tile_load(
            U_out, shape=(block_size, block_size), offset=(j, i), storage="shared", bounds_check=False, aligned=True
          )
          wp.tile_matmul(wp.tile_transpose(U_jk_tile), U_ji_tile, A_ki_tile, alpha=-1.0)

        wp.tile_lower_solve_inplace(wp.tile_transpose(A_kk_tile), A_ki_tile)
        panel_border = wp.tile_view(A_ki_tile, shape=(block_size, 1), offset=(0, border_size))
        if i + block_size == matrix_size:
          wp.tile_assign(rhs_tile, panel_border, offset=(k, 0))
        wp.tile_store(U_out, A_ki_tile, offset=(k, i), bounds_check=False, aligned=True)

    for i in range(matrix_size - block_size, -1, -block_size):
      i_end = i + block_size
      tmp_tile = wp.tile_view(rhs_tile, shape=(block_size, 1), offset=(i, 0))
      for j in range(i_end, matrix_size, block_size):
        U_tile = wp.tile_load(
          U_out, shape=(block_size, block_size), offset=(i, j), storage="shared", bounds_check=False, aligned=True
        )
        x_tile = wp.tile_view(rhs_tile, shape=(block_size, 1), offset=(j, 0))
        wp.tile_matmul(U_tile, x_tile, tmp_tile, alpha=-1.0)

      U_tile = wp.tile_load(
        U_out, shape=(block_size, block_size), offset=(i, i), storage="shared", bounds_check=False, aligned=True
      )
      wp.tile_upper_solve_inplace(U_tile, tmp_tile)

    sums = wp.vec2(0.0)
    if wp.static(WITH_NEWTON_DECREMENT):
      sums = wp.static(_create_newton_decrement_func(matrix_size_static, vector_size_static))(rhs_tile, b, result_out)
    else:
      wp.tile_store(result_out, rhs_tile, offset=(0, 0), bounds_check=False)

    return sums

  return blocked_cholesky_augmented_factorize_solve_func


@lru_cache(maxsize=None)
def _create_blocked_cholesky_solve_func(
  block_size: int,
  matrix_size_static: int,
  with_newton_decrement: bool,
  vector_size_static: int,
):
  WITH_NEWTON_DECREMENT = with_newton_decrement

  @wp.func
  def blocked_cholesky_solve_func(
    # In:
    U: wp.array2d[float],
    b: wp.array2d[float],
    matrix_size: int,
    # Out:
    result_out: wp.array2d[float],
  ):
    """Block Cholesky solve.

    Solves A x = b given the Cholesky factor U (A = U^T U) using blocked forward and backward
    substitution.
    """
    rhs_tile = wp.tile_load(b, shape=(matrix_size_static, 1), offset=(0, 0), storage="shared", bounds_check=False)

    # Forward substitution: solve U^T y = b
    for i in range(0, matrix_size, block_size):
      rhs_view = wp.tile_view(rhs_tile, shape=(block_size, 1), offset=(i, 0))
      for j in range(0, i, block_size):
        U_block = wp.tile_load(
          U, shape=(block_size, block_size), offset=(j, i), storage="shared", bounds_check=False, aligned=True
        )
        y_block = wp.tile_view(rhs_tile, shape=(block_size, 1), offset=(j, 0))
        wp.tile_matmul(wp.tile_transpose(U_block), y_block, rhs_view, alpha=-1.0)

      U_tile = wp.tile_load(
        U, shape=(block_size, block_size), offset=(i, i), storage="shared", bounds_check=False, aligned=True
      )
      wp.tile_lower_solve_inplace(wp.tile_transpose(U_tile), rhs_view)

    # Backward substitution: solve U x = y
    for i in range(matrix_size - block_size, -1, -block_size):
      i_end = i + block_size
      tmp_tile = wp.tile_view(rhs_tile, shape=(block_size, 1), offset=(i, 0))
      for j in range(i_end, matrix_size, block_size):
        U_tile = wp.tile_load(
          U, shape=(block_size, block_size), offset=(i, j), storage="shared", bounds_check=False, aligned=True
        )
        x_tile = wp.tile_view(rhs_tile, shape=(block_size, 1), offset=(j, 0))
        wp.tile_matmul(U_tile, x_tile, tmp_tile, alpha=-1.0)
      U_tile = wp.tile_load(
        U, shape=(block_size, block_size), offset=(i, i), storage="shared", bounds_check=False, aligned=True
      )

      wp.tile_upper_solve_inplace(U_tile, tmp_tile)

    sums = wp.vec2(0.0)
    if wp.static(WITH_NEWTON_DECREMENT):
      sums = wp.static(_create_newton_decrement_func(matrix_size_static, vector_size_static))(rhs_tile, b, result_out)
    else:
      wp.tile_store(result_out, rhs_tile, offset=(0, 0), bounds_check=False)

    return sums

  return blocked_cholesky_solve_func


def create_blocked_cholesky_augmented_factorize_solve_func(block_size: int, matrix_size_static: int):
  return _create_blocked_cholesky_augmented_factorize_solve_func(block_size, matrix_size_static, False, 0)


def create_blocked_cholesky_augmented_factorize_solve_newton_func(
  block_size: int, matrix_size_static: int, vector_size_static: int, pool_tile: int = 0
):
  return _create_blocked_cholesky_augmented_factorize_solve_func(
    block_size, matrix_size_static, True, vector_size_static, pool_tile
  )


def create_blocked_cholesky_solve_func(block_size: int, matrix_size_static: int):
  return _create_blocked_cholesky_solve_func(block_size, matrix_size_static, False, 0)


def create_blocked_cholesky_solve_newton_func(block_size: int, matrix_size_static: int, vector_size_static: int):
  return _create_blocked_cholesky_solve_func(block_size, matrix_size_static, True, vector_size_static)


@wp.func_native(
  snippet="""
#if defined(__CUDA_ARCH__)
    return __ffsll((long long)x) - 1;
#else
    return __builtin_ctzll((unsigned long long)x);
#endif
"""
)
def ctz64(x: wp.uint64) -> int: ...


@wp.func_native(
  snippet="""
#if defined(__CUDA_ARCH__)
    return __clzll((long long)x);
#else
    return __builtin_clzll((unsigned long long)x);
#endif
"""
)
def clz64(x: wp.uint64) -> int: ...


@wp.func_native(snippet="WP_TILE_SYNC();")
def _tile_sync(): ...


@lru_cache(maxsize=None)
def _create_blocked_cholesky_sparse_tiles_factorize_solve_func(
  block_size: int,
  matrix_size_static: int,
  with_newton_decrement: bool,
  vector_size_static: int,
):
  WITH_NEWTON_DECREMENT = with_newton_decrement
  nwords_static = (matrix_size_static // block_size + 63) // 64

  @wp.func
  def blocked_cholesky_sparse_tiles_factorize_solve_func(
    # In:
    A: wp.array2d[float],
    b: wp.array2d[float],
    rhs_work: wp.array2d[float],
    row_mask: wp.array2d[wp.uint64],
    col_mask: wp.array2d[wp.uint64],
    tile_is_diag: wp.array[int],
    matrix_size: int,
    # Out:
    U_out: wp.array2d[float],
    result_out: wp.array2d[float],
  ):
    """Reverse block Cholesky factorization and solve skipping zero and diagonal tiles."""
    rhs_tile = wp.tile_load(
      rhs_work,
      shape=(matrix_size_static, 1),
      offset=(0, 0),
      storage="shared",
      bounds_check=False,
    )
    ntiles = matrix_size // block_size

    # Reverse elimination (tk = ntiles - 1 down to 0): factor A = R R^T where R is
    # block-upper-triangular with diagonal blocks R_{tk,tk} = U_{tk,tk}^T and
    # off-diagonal blocks R_{ti,tk} = S_{ti,tk} U_{tk,tk}^{-1} (ti < tk).
    for tk in range(ntiles - 1, -1, -1):
      if tile_is_diag[tk] == 0:
        k = tk * block_size
        rhs_view = wp.tile_view(rhs_tile, shape=(block_size, 1), offset=(k, 0))

        A_kk_tile = wp.tile_load(
          A,
          shape=(block_size, block_size),
          offset=(k, k),
          storage="shared",
          bounds_check=False,
          aligned=True,
        )

        for w in range(wp.static(nwords_static)):
          m = row_mask[tk, w]
          while m != wp.uint64(0):
            tj = w * 64 + ctz64(m)
            m = m & (m - wp.uint64(1))
            j = tj * block_size
            R_kj_tile = wp.tile_load(
              U_out,
              shape=(block_size, block_size),
              offset=(k, j),
              storage="shared",
              bounds_check=False,
              aligned=True,
            )
            wp.tile_matmul(R_kj_tile, wp.tile_transpose(R_kj_tile), A_kk_tile, alpha=-1.0)

            y_block = wp.tile_view(rhs_tile, shape=(block_size, 1), offset=(j, 0))
            wp.tile_matmul(R_kj_tile, y_block, rhs_view, alpha=-1.0)

        wp.tile_cholesky_inplace(A_kk_tile, fill_mode="upper")
        wp.tile_store(U_out, A_kk_tile, offset=(k, k), bounds_check=False, aligned=True)

        wp.tile_lower_solve_inplace(wp.tile_transpose(A_kk_tile), rhs_view)

        for w_i in range(wp.static(nwords_static)):
          cmask = col_mask[tk, w_i]
          while cmask != wp.uint64(0):
            ti = w_i * 64 + ctz64(cmask)
            cmask = cmask & (cmask - wp.uint64(1))
            i = ti * block_size
            A_ik_tile = wp.tile_load(
              A,
              shape=(block_size, block_size),
              offset=(i, k),
              storage="shared",
              bounds_check=False,
              aligned=True,
            )

            for w_j in range(wp.static(nwords_static)):
              m_ik = row_mask[tk, w_j] & row_mask[ti, w_j]
              while m_ik != wp.uint64(0):
                tj = w_j * 64 + ctz64(m_ik)
                m_ik = m_ik & (m_ik - wp.uint64(1))
                j = tj * block_size
                R_ij_tile = wp.tile_load(
                  U_out,
                  shape=(block_size, block_size),
                  offset=(i, j),
                  storage="shared",
                  bounds_check=False,
                  aligned=True,
                )
                R_kj_tile = wp.tile_load(
                  U_out,
                  shape=(block_size, block_size),
                  offset=(k, j),
                  storage="shared",
                  bounds_check=False,
                  aligned=True,
                )
                wp.tile_matmul(
                  R_ij_tile,
                  wp.tile_transpose(R_kj_tile),
                  A_ik_tile,
                  alpha=-1.0,
                )

            wp.tile_lower_solve_inplace(wp.tile_transpose(A_kk_tile), wp.tile_transpose(A_ik_tile))
            wp.tile_store(
              U_out,
              A_ik_tile,
              offset=(i, k),
              bounds_check=False,
              aligned=True,
            )

    # Second substitution (ti = 0 to ntiles - 1): solve R^T x = y
    for ti in range(ntiles):
      if tile_is_diag[ti] == 0:
        i = ti * block_size
        tmp_tile = wp.tile_view(rhs_tile, shape=(block_size, 1), offset=(i, 0))
        for w in range(wp.static(nwords_static)):
          cmask = col_mask[ti, w]
          while cmask != wp.uint64(0):
            tk = w * 64 + ctz64(cmask)
            cmask = cmask & (cmask - wp.uint64(1))
            k = tk * block_size
            R_ki_tile = wp.tile_load(
              U_out,
              shape=(block_size, block_size),
              offset=(k, i),
              storage="shared",
              bounds_check=False,
              aligned=True,
            )
            x_tile = wp.tile_view(rhs_tile, shape=(block_size, 1), offset=(k, 0))
            wp.tile_matmul(wp.tile_transpose(R_ki_tile), x_tile, tmp_tile, alpha=-1.0)

        U_tile = wp.tile_load(
          U_out,
          shape=(block_size, block_size),
          offset=(i, i),
          storage="shared",
          bounds_check=False,
          aligned=True,
        )
        wp.tile_upper_solve_inplace(U_tile, tmp_tile)

    sums = wp.vec2(0.0)
    if wp.static(WITH_NEWTON_DECREMENT):
      sums = wp.static(_create_newton_decrement_func(matrix_size_static, vector_size_static))(rhs_tile, b, result_out)
    else:
      active_solution = wp.tile_view(rhs_tile, shape=(vector_size_static, 1), offset=(0, 0))
      wp.tile_store(result_out, active_solution, offset=(0, 0), bounds_check=False)
    return sums

  return blocked_cholesky_sparse_tiles_factorize_solve_func


def create_blocked_cholesky_sparse_tiles_factorize_solve_func(
  block_size: int, matrix_size_static: int, vector_size_static: int
):
  return _create_blocked_cholesky_sparse_tiles_factorize_solve_func(block_size, matrix_size_static, False, vector_size_static)


def create_blocked_cholesky_sparse_tiles_factorize_solve_newton_func(
  block_size: int, matrix_size_static: int, vector_size_static: int
):
  return _create_blocked_cholesky_sparse_tiles_factorize_solve_func(block_size, matrix_size_static, True, vector_size_static)


@lru_cache(maxsize=None)
def _create_blocked_cholesky_sparse_tiles_solve_func(
  block_size: int,
  matrix_size_static: int,
  with_newton_decrement: bool,
  vector_size_static: int,
):
  WITH_NEWTON_DECREMENT = with_newton_decrement
  nwords_static = (matrix_size_static // block_size + 63) // 64

  @wp.func
  def blocked_cholesky_sparse_tiles_solve_func(
    # In:
    U: wp.array2d[float],
    b: wp.array2d[float],
    rhs_work: wp.array2d[float],
    row_mask: wp.array2d[wp.uint64],
    col_mask: wp.array2d[wp.uint64],
    tile_is_diag: wp.array[int],
    matrix_size: int,
    # Out:
    result_out: wp.array2d[float],
  ):
    """Reverse block Cholesky solve skipping zero and diagonal tiles."""
    rhs_tile = wp.tile_load(
      rhs_work,
      shape=(matrix_size_static, 1),
      offset=(0, 0),
      storage="shared",
      bounds_check=False,
    )
    ntiles = matrix_size // block_size

    # First substitution (tk = ntiles - 1 down to 0): solve R y = b
    for tk in range(ntiles - 1, -1, -1):
      if tile_is_diag[tk] == 0:
        k = tk * block_size
        rhs_view = wp.tile_view(rhs_tile, shape=(block_size, 1), offset=(k, 0))
        for w in range(wp.static(nwords_static)):
          rmask = row_mask[tk, w]
          while rmask != wp.uint64(0):
            tj = w * 64 + ctz64(rmask)
            rmask = rmask & (rmask - wp.uint64(1))
            j = tj * block_size
            R_kj_tile = wp.tile_load(
              U,
              shape=(block_size, block_size),
              offset=(k, j),
              storage="shared",
              bounds_check=False,
              aligned=True,
            )
            y_block = wp.tile_view(rhs_tile, shape=(block_size, 1), offset=(j, 0))
            wp.tile_matmul(R_kj_tile, y_block, rhs_view, alpha=-1.0)

        U_tile = wp.tile_load(
          U,
          shape=(block_size, block_size),
          offset=(k, k),
          storage="shared",
          bounds_check=False,
          aligned=True,
        )
        wp.tile_lower_solve_inplace(wp.tile_transpose(U_tile), rhs_view)

    # Second substitution (ti = 0 to ntiles - 1): solve R^T x = y
    for ti in range(ntiles):
      if tile_is_diag[ti] == 0:
        i = ti * block_size
        tmp_tile = wp.tile_view(rhs_tile, shape=(block_size, 1), offset=(i, 0))
        for w in range(wp.static(nwords_static)):
          cmask = col_mask[ti, w]
          while cmask != wp.uint64(0):
            tk = w * 64 + ctz64(cmask)
            cmask = cmask & (cmask - wp.uint64(1))
            k = tk * block_size
            R_ki_tile = wp.tile_load(
              U,
              shape=(block_size, block_size),
              offset=(k, i),
              storage="shared",
              bounds_check=False,
              aligned=True,
            )
            x_tile = wp.tile_view(rhs_tile, shape=(block_size, 1), offset=(k, 0))
            wp.tile_matmul(wp.tile_transpose(R_ki_tile), x_tile, tmp_tile, alpha=-1.0)
        U_tile = wp.tile_load(
          U,
          shape=(block_size, block_size),
          offset=(i, i),
          storage="shared",
          bounds_check=False,
          aligned=True,
        )
        wp.tile_upper_solve_inplace(U_tile, tmp_tile)

    sums = wp.vec2(0.0)
    if wp.static(WITH_NEWTON_DECREMENT):
      sums = wp.static(_create_newton_decrement_func(matrix_size_static, vector_size_static))(rhs_tile, b, result_out)
    else:
      active_solution = wp.tile_view(rhs_tile, shape=(vector_size_static, 1), offset=(0, 0))
      wp.tile_store(result_out, active_solution, offset=(0, 0), bounds_check=False)
    return sums

  return blocked_cholesky_sparse_tiles_solve_func


def create_blocked_cholesky_sparse_tiles_solve_func(
  block_size: int,
  matrix_size_static: int,
  vector_size_static: int,
  with_newton_decrement: bool = False,
):
  return _create_blocked_cholesky_sparse_tiles_solve_func(
    block_size, matrix_size_static, with_newton_decrement, vector_size_static
  )


def create_blocked_cholesky_sparse_tiles_solve_newton_func(block_size: int, matrix_size_static: int, vector_size_static: int):
  return _create_blocked_cholesky_sparse_tiles_solve_func(block_size, matrix_size_static, True, vector_size_static)


@lru_cache(maxsize=None)
def create_blocked_cholesky_sparse_tiles_solve_warp_func(
  block_size: int,
  matrix_size_static: int,
  vector_size_static: int,
  block_dim: int,
  with_newton_decrement: bool = False,
):
  WITH_NEWTON_DECREMENT = with_newton_decrement
  nwords_static = (matrix_size_static // block_size + 63) // 64
  nwarps = block_dim // block_size
  if block_dim % block_size != 0 or nwarps <= 0 or block_size % nwarps != 0:
    raise ValueError(f"block_dim ({block_dim}) must be a positive multiple of block_size ({block_size}) dividing block_size^2")
  rows_per_warp = block_size // nwarps
  vec_rows = wp.types.vector(length=rows_per_warp, dtype=float)

  @wp.func
  def blocked_cholesky_sparse_tiles_solve_warp_func(
    # In:
    U: wp.array2d[float],
    b: wp.array2d[float],
    row_mask: wp.array2d[wp.uint64],
    col_mask: wp.array2d[wp.uint64],
    tile_is_diag: wp.array[int],
    matrix_size: int,
    tid: int,
    # Out:
    rhs_work_out: wp.array2d[float],
    result_out: wp.array2d[float],
  ):
    """Warp-cooperative reverse sparse-tile Cholesky solve updating rhs_work_out in place."""
    # Each warp owns rows_per_warp striped rows (k + p * nwarps + warp); lanes span tile columns.
    lane = tid % wp.static(block_size)
    warp = tid // wp.static(block_size)
    ntiles = matrix_size // wp.static(block_size)

    # First substitution (tk = ntiles - 1 down to 0): solve R * y = b
    for tk in range(ntiles - 1, -1, -1):
      if tile_is_diag[tk] == 0:
        k = tk * wp.static(block_size)
        acc = vec_rows()
        has_offdiag = False
        for ww in range(wp.static(nwords_static)):
          rmask = row_mask[tk, ww]
          if rmask != wp.uint64(0):
            has_offdiag = True
          while rmask != wp.uint64(0):
            tj = ww * 64 + ctz64(rmask)
            rmask = rmask & (rmask - wp.uint64(1))
            j = tj * wp.static(block_size)
            yj = rhs_work_out[j + lane, 0]
            for p in range(wp.static(rows_per_warp)):
              acc[p] = acc[p] + U[k + p * wp.static(nwarps) + warp, j + lane] * yj

        rhs_view = wp.tile_load(
          rhs_work_out, shape=(wp.static(block_size), 1), offset=(k, 0), storage="shared", bounds_check=False
        )
        if has_offdiag:
          # Reduce each stripe across lanes (axis=1) and subtract from the matching nwarps slice.
          for p in range(wp.static(rows_per_warp)):
            t_p = wp.tile_reshape(wp.tile(acc[p]), shape=(wp.static(nwarps), wp.static(block_size)))
            row_sum_p = wp.tile_reshape(wp.tile_sum(t_p, axis=1), shape=(wp.static(nwarps), 1))
            sub_view = wp.tile_view(rhs_view, shape=(wp.static(nwarps), 1), offset=(p * wp.static(nwarps), 0))
            wp.tile_assign(rhs_view, sub_view - row_sum_p, offset=(p * wp.static(nwarps), 0))

        U_tile = wp.tile_load(
          U,
          shape=(wp.static(block_size), wp.static(block_size)),
          offset=(k, k),
          storage="shared",
          bounds_check=False,
          aligned=True,
        )
        wp.tile_lower_solve_inplace(wp.tile_transpose(U_tile), rhs_view)
        wp.tile_store(rhs_work_out, rhs_view, offset=(k, 0), bounds_check=False)
        # Ensure all warps observe the updated rhs_work_out slice before the next tile reads it.
        _tile_sync()

    # Second substitution (ti = 0 to ntiles - 1): solve R' * x = y
    for ti in range(ntiles):
      if tile_is_diag[ti] == 0:
        i = ti * wp.static(block_size)
        col = i + lane
        acc_c = float(0.0)
        has_offdiag = False
        for ww in range(wp.static(nwords_static)):
          cmask = col_mask[ti, ww]
          if cmask != wp.uint64(0):
            has_offdiag = True
          while cmask != wp.uint64(0):
            tk = ww * 64 + ctz64(cmask)
            cmask = cmask & (cmask - wp.uint64(1))
            k = tk * wp.static(block_size)
            for p in range(wp.static(rows_per_warp)):
              r = k + p * wp.static(nwarps) + warp
              acc_c += U[r, col] * rhs_work_out[r, 0]

        tmp_tile = wp.tile_load(
          rhs_work_out, shape=(wp.static(block_size), 1), offset=(i, 0), storage="shared", bounds_check=False
        )
        if has_offdiag:
          # Reduce partial column dot products across warps (axis=0) in one pass.
          acc_tile = wp.tile_reshape(wp.tile(acc_c), shape=(wp.static(nwarps), wp.static(block_size)))
          col_sum_tile = wp.tile_reshape(wp.tile_sum(acc_tile, axis=0), shape=(wp.static(block_size), 1))
          tmp_tile = tmp_tile - col_sum_tile
        U_tile = wp.tile_load(
          U,
          shape=(wp.static(block_size), wp.static(block_size)),
          offset=(i, i),
          storage="shared",
          bounds_check=False,
          aligned=True,
        )
        wp.tile_upper_solve_inplace(U_tile, tmp_tile)
        wp.tile_store(rhs_work_out, tmp_tile, offset=(i, 0), bounds_check=False)
        # Ensure all warps observe the updated rhs_work_out slice before the next tile reads it.
        _tile_sync()

    if wp.static(WITH_NEWTON_DECREMENT):
      ss = float(0.0)
      gs = float(0.0)
      idx = tid
      while idx < wp.static(vector_size_static):
        sol = rhs_work_out[idx, 0]
        result_out[idx, 0] = -sol
        ss += sol * sol
        gs += b[idx, 0] * sol
        idx += wp.static(block_dim)
      return wp.vec2(wp.tile_sum(wp.tile(ss))[0], wp.tile_sum(wp.tile(gs))[0])

    idx = tid
    while idx < wp.static(vector_size_static):
      result_out[idx, 0] = rhs_work_out[idx, 0]
      idx += wp.static(block_dim)
    return wp.vec2(0.0)

  return blocked_cholesky_sparse_tiles_solve_warp_func
