"""5-member Parametric DeepONet ensemble with log1p crack transform and linear skip."""

import numpy as np
import jax
import jax.numpy as jnp
import optax
from flax import linen as nn
from flax.training import train_state

from .constants import ELECTROLYTES


def fwd_transform(Y_raw):
    Y_t = Y_raw.copy()
    Y_t[:, 1] = np.log1p(np.maximum(0.0, Y_t[:, 1]))
    return Y_t

def inv_transform(Y_t):
    Y_raw = Y_t.copy()
    Y_raw[:, 1] = np.maximum(0.0, np.expm1(Y_raw[:, 1]))
    return Y_raw

Ys_tr_t = fwd_transform(Ys_tr_raw)
ys_mean = Ys_tr_t.mean(axis=0, keepdims=True)
ys_std  = Ys_tr_t.std(axis=0, keepdims=True) + 1e-6
Ys_tr_n = (Ys_tr_t - ys_mean) / ys_std

class ScalarDeepONetV42(nn.Module):
    width: int = 64

    @nn.compact
    def __call__(self, x):
        branch = x[:, :4]
        trunk  = x[:, 4:5]
        for _ in range(2):
            branch = nn.silu(nn.Dense(self.width)(branch))
            trunk  = nn.silu(nn.Dense(self.width)(trunk))
        h = jnp.concatenate([branch * trunk, branch, trunk], axis=-1)
        h = nn.silu(nn.Dense(self.width)(h))
        # Linear residual skip anchors smooth out-of-range extrapolation
        return nn.Dense(3)(h) + nn.Dense(3)(x)

model_don = ScalarDeepONetV42()


def build_scalar_dataset(specs, traj_indices, tau_uni, all_V, all_crack, all_cap):
    Xs, Ys = [], []
    for i in traj_indices:
        sp = specs[i]
        el_id = ELECTROLYTES[sp["el"]]["id"]
        for k, t_val in enumerate(tau_uni):
            Xs.append([sp["P"] / 45.0, sp["C"] / 0.50, el_id, sp["Gc"] / 2.0, float(t_val)])
            Ys.append([float(all_V[i, k]), float(all_crack[i, k]), float(all_cap[i, k])])
    return np.array(Xs, dtype=np.float32), np.array(Ys, dtype=np.float32)


def train_deeponet_ensemble(Xs_tr, Ys_tr_raw, n_ens=5, epochs=1800, batch_size=256):
    Ys_tr_t = fwd_transform(Ys_tr_raw)
    ys_mean = Ys_tr_t.mean(axis=0, keepdims=True)
    ys_std = Ys_tr_t.std(axis=0, keepdims=True) + 1e-6
    Ys_tr_n = (Ys_tr_t - ys_mean) / ys_std

    model = ScalarDeepONetV42()
    steps = max(1, len(Xs_tr) // batch_size)

    @jax.jit
    def train_step(st, xb, yb):
        def loss_fn(p):
            pred = st.apply_fn(p, xb)
            return jnp.mean((pred - yb) ** 2)
        loss, grads = jax.value_and_grad(loss_fn)(st.params)
        return st.apply_gradients(grads=grads), loss

    ens_params, losses_all = [], []
    for m_i in range(n_ens):
        p_init = model.init(jax.random.PRNGKey(100 + m_i), jnp.ones((1, 5)))
        sched = optax.cosine_decay_schedule(3.0e-3, epochs * steps, alpha=0.01)
        st = train_state.TrainState.create(
            apply_fn=model.apply, params=p_init,
            tx=optax.adamw(learning_rate=sched, weight_decay=2.0e-3),
        )
        losses_m = []
        rng_m = np.random.default_rng(500 + m_i)
        for _ in range(epochs):
            perm = rng_m.permutation(len(Xs_tr))
            ep_l = 0.0
            for b in range(0, len(Xs_tr), batch_size):
                idx_b = perm[b:b + batch_size]
                st, l = train_step(st, jnp.asarray(Xs_tr[idx_b]), jnp.asarray(Ys_tr_n[idx_b]))
                ep_l += float(l) * len(idx_b)
            losses_m.append(ep_l / len(Xs_tr))
        ens_params.append(st.params)
        losses_all.append(losses_m)

    return model, ens_params, ys_mean, ys_std, np.mean(losses_all, axis=0).tolist()


def predict_deeponet_ensemble(model, ens_params, X_in, ys_mean, ys_std, Ys_tr_raw):
    @jax.jit
    def eval_fn(p, xb):
        return model.apply(p, xb)

    preds_raw = []
    for p in ens_params:
        y_n = np.asarray(eval_fn(p, jnp.asarray(X_in)))
        y_t = y_n * ys_std + ys_mean
        preds_raw.append(inv_transform(y_t))
    preds_raw = np.stack(preds_raw, axis=0)
    raw_std = Ys_tr_raw.std(axis=0)
    std_eff = np.sqrt(preds_raw.var(axis=0) + (0.008 * raw_std) ** 2)
    return preds_raw.mean(axis=0), std_eff
