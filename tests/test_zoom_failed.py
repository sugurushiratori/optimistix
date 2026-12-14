"""Zoom must not accept an unchecked point when the search fails without any trial point
that satisfies the decrease condition (e.g. the loss is NaN on the descent side)."""
import equinox as eqx
import jax
import jax.numpy as jnp
import optimistix as optx


jax.config.update("jax_enable_x64", True)


def _nanwall(y, args):
    f = jnp.sum((y - 1.0) ** 2)
    return jnp.where(jnp.all(y <= 0.0), f, jnp.nan), None


def test_zoom_failed_search_keeps_point():
    solver = eqx.tree_at(lambda s: s.search, optx.SSBroyden(rtol=1e-14, atol=1e-14),
                         optx.Zoom(initial_guess_strategy="one"))
    y = jnp.zeros(2)
    f_struct, aux_struct = jax.eval_shape(lambda: _nanwall(y, None))
    state = solver.init(_nanwall, y, None, options={}, f_struct=f_struct, aux_struct=aux_struct,
                        tags=frozenset())
    step = jax.jit(lambda y, st: solver.step(_nanwall, y, None, options={}, state=st, tags=frozenset()))
    for _ in range(70):
        y, state, _ = step(y, state)
        assert bool(jnp.all(jnp.isfinite(y)))
        assert bool(jnp.isfinite(_nanwall(y, None)[0]))


def test_lssbroyden_failed_search_keeps_point():
    solver = optx.LSSBroyden(rtol=1e-14, atol=1e-14, history_length=5)
    y = jnp.zeros(2)
    f_struct, aux_struct = jax.eval_shape(lambda: _nanwall(y, None))
    state = solver.init(_nanwall, y, None, options={}, f_struct=f_struct, aux_struct=aux_struct,
                        tags=frozenset())
    for _ in range(40):
        y, state, _ = solver.step(_nanwall, y, None, options={}, state=state, tags=frozenset())
        assert bool(jnp.all(jnp.isfinite(y)))
