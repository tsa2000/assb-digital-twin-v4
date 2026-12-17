"""4-channel 2D Fourier Neural Operator with MC Dropout and Split Conformal UQ."""

import time
import numpy as np
import jax
import jax.numpy as jnp
import optax
from flax import linen as nn
from flax.training import train_state

from .constants import ELECTROLYTES


class SpectralConv2d(nn.Module):
    out_channels: int
    modes1: int
    modes2: int

    @nn.compact
    def __call__(self, x):
        B, H, W, C = x.shape
        scale = 1.0 / (C * self.out_channels)
        w1_r = self.param("w1_r", nn.initializers.normal(scale), (C, self.out_channels, self.modes1, self.modes2))
        w1_i = self.param("w1_i", nn.initializers.normal(scale), (C, self.out_channels, self.modes1, self.modes2))
        w2_r = self.param("w2_r", nn.initializers.normal(scale), (C, self.out_channels, self.modes1, self.modes2))
        w2_i = self.param("w2_i", nn.initializers.normal(scale), (C, self.out_channels, self.modes1, self.modes2))
        w1 = w1_r + 1j * w1_i
        w2 = w2_r + 1j * w2_i
        x_ft = jnp.fft.rfft2(x, axes=(1, 2))
        out_ft = jnp.zeros((B, H, W // 2 + 1, self.out_channels), dtype=jnp.complex64)
        out_ft = out_ft.at[:, :self.modes1, :self.modes2, :].set(
            jnp.einsum("bxyc,coxy->bxyo", x_ft[:, :self.modes1, :self.modes2, :], w1)
        )
        out_ft = out_ft.at[:, -self.modes1:, :self.modes2, :].set(
            jnp.einsum("bxyc,coxy->bxyo", x_ft[:, -self.modes1:, :self.modes2, :], w2)
        )
        return jnp.fft.irfft2(out_ft, s=(H, W), axes=(1, 2))

class FNO2dUQ(nn.Module):
    width: int = 36
    modes1: int = 14
    modes2: int = 12
    out_channels: int = 4
    dropout_rate: float = 0.025

    @nn.compact
    def __call__(self, x, deterministic: bool = True):
        x = nn.Dense(self.width)(x)
        for _ in range(3):
            x1 = SpectralConv2d(self.width, self.modes1, self.modes2)(x)
            x2 = nn.Dense(self.width)(x)
            x  = nn.gelu(x1 + x2)
            x  = nn.Dropout(rate=self.dropout_rate)(x, deterministic=deterministic)
        x = nn.gelu(nn.Dense(64)(x))
        x = nn.Dropout(rate=self.dropout_rate)(x, deterministic=deterministic)
        return nn.Dense(self.out_channels)(x)



def build_fno_tensors(specs, traj_indices, all_snaps, all_taus4, in_nmc_grid, sdf_iface_grid, x_norm_grid):
    nx, ny = in_nmc_grid.shape
    X_list, Y_list = [], []
    for i in traj_indices:
        sp = specs[i]
        el_id = ELECTROLYTES[sp["el"]]["id"]
        for k in range(4):
            tau_k = float(all_taus4[i, k])
            ch_in = np.stack([
                in_nmc_grid, sdf_iface_grid,
                np.full((nx, ny), sp["P"] / 45.0, dtype=np.float32),
                np.full((nx, ny), sp["C"] / 0.50, dtype=np.float32),
                np.full((nx, ny), tau_k, dtype=np.float32),
                np.full((nx, ny), el_id, dtype=np.float32),
                np.full((nx, ny), sp["Gc"] / 2.0, dtype=np.float32),
                x_norm_grid,
            ], axis=-1)
            X_list.append(ch_in)
            Y_list.append(np.transpose(all_snaps[i, k], (1, 2, 0)))
    return np.array(X_list, dtype=np.float32), np.array(Y_list, dtype=np.float32)


def train_fno(X_tr, Y_tr_raw, epochs=400, batch_size=16, seed=0):
    nx, ny = X_tr.shape[1], X_tr.shape[2]
    y_mean = Y_tr_raw.mean(axis=(0, 1, 2), keepdims=True)
    y_std = Y_tr_raw.std(axis=(0, 1, 2), keepdims=True) + 1e-6
    Y_tr = (Y_tr_raw - y_mean) / y_std

    model = FNO2dUQ()
    key = jax.random.PRNGKey(seed)
    params = model.init(key, jnp.ones((1, nx, ny, 8)), deterministic=True)
    steps_per_ep = max(1, len(X_tr) // batch_size)
    sched = optax.cosine_decay_schedule(2.0e-3, epochs * steps_per_ep, alpha=0.02)
    state = train_state.TrainState.create(
        apply_fn=model.apply, params=params,
        tx=optax.adamw(learning_rate=sched, weight_decay=5e-5),
    )

    ch_w = jnp.array([1.5, 2.5, 1.0, 1.2], dtype=jnp.float32)

    @jax.jit
    def train_step(st, xb, yb_norm, xi_raw, rng_k):
        def loss_fn(p):
            pred = st.apply_fn(p, xb, deterministic=False, rngs={"dropout": rng_k})
            err = pred - yb_norm
            focal = 1.0 + 3.0 * jnp.clip(xi_raw[..., None], 0.0, 1.0)
            w_map = ch_w * jnp.concatenate([focal, focal, jnp.ones_like(focal), jnp.ones_like(focal)], axis=-1)
            return jnp.mean(w_map * (err**2)) + 0.15 * jnp.mean(w_map * jnp.abs(err))
        loss, grads = jax.value_and_grad(loss_fn)(st.params)
        return st.apply_gradients(grads=grads), loss

    losses = []
    for ep in range(epochs):
        perm = np.random.default_rng(ep).permutation(len(X_tr))
        ep_loss = 0.0
        for b in range(0, len(X_tr), batch_size):
            idx_b = perm[b:b + batch_size]
            key, subk = jax.random.split(key)
            state, l = train_step(
                state, jnp.asarray(X_tr[idx_b]), jnp.asarray(Y_tr[idx_b]),
                jnp.asarray(Y_tr_raw[idx_b, ..., 1]), subk
            )
            ep_loss += float(l) * len(idx_b)
        losses.append(ep_loss / len(X_tr))

    return model, state.params, y_mean, y_std, losses


def predict_fno_uq(model, params, X_in, y_mean, y_std, n_mc=50, seed=123):
    @jax.jit
    def mc_pass(p, xb, rng_k):
        return model.apply(p, xb, deterministic=False, rngs={"dropout": rng_k})

    preds = []
    k_loc = jax.random.PRNGKey(seed)
    for _ in range(n_mc):
        k_loc, sk = jax.random.split(k_loc)
        p_norm = np.asarray(mc_pass(params, jnp.asarray(X_in), sk))
        preds.append(p_norm * y_std + y_mean)
    preds = np.stack(preds, axis=0)
    return preds.mean(axis=0), np.maximum(preds.std(axis=0), 1e-6)
