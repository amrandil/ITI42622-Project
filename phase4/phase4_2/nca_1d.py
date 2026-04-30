# -*- coding: utf-8 -*-
"""
1D Neural Cellular Automaton for CartPole (Phase 4.2).

Vendored and adapted from SelfOrgControl/NeuralCA.py (Variengien et al., 2021):
- 2D grid (32, 32) -> 1D ring of length 264
- Conv2D -> Conv1D with toroidal padding
- Two scalar Q-outputs = mean of 6 "left" + mean of 6 "right" output cells
- CartPole observations (4,) expanded to 12 input values via a fixed Eulerian path

See phase4/phase4_2/phase4_specs.md for the layout.
"""
from __future__ import annotations

import os
import json
import time

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Conv1D
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------- #
# Topology (must match phase4/phase4_2/phase4_specs.md)
# --------------------------------------------------------------------------- #
# Observation indices: a=0 (x), b=1 (ẋ), c=2 (θ), d=3 (θ̇)
# Eulerian path on K4: a – d – c – d – b – d – a – c – b – c – a – b
GRID_LEN = 264
BUFFER_B = 10
STEP = 1 + BUFFER_B + 1 + BUFFER_B  # 22

# Maps each of 12 path positions to an observation index {a,b,c,d} = {0,1,2,3}
EULERIAN_PATH = [0, 3, 2, 3, 1, 3, 0, 2, 1, 2, 0, 1]
EULERIAN_PATH_ARR = np.array(EULERIAN_PATH, dtype=np.intp)

# Input at start of each segment: 0, 22, 44, ...
INPUT_CELL_POSITIONS = [i * STEP for i in range(12)]
# One output in the middle of each buffer: input_pos + 11
OUTPUT_CELL_POSITIONS = [p + BUFFER_B + 1 for p in INPUT_CELL_POSITIONS]

# 12 output cells in path / edge order; index into *that* order (not global grid)
LEFT_OUT_IDX = [0, 1, 3, 6, 7, 10]
RIGHT_OUT_IDX = [2, 4, 5, 8, 9, 11]
LEFT_OUT_TF = tf.constant(LEFT_OUT_IDX, dtype=tf.int32)
RIGHT_OUT_TF = tf.constant(RIGHT_OUT_IDX, dtype=tf.int32)

# --------------------------------------------------------------------------- #
# Utils
# --------------------------------------------------------------------------- #
ALL_TIMES = {}


def init_chrono(t_id: str) -> None:
    ALL_TIMES[t_id] = time.process_time()


def get_chrono(t_id: str) -> None:
    t = time.process_time()
    print("-- " + t_id + " - chrono: ", ALL_TIMES[t_id] - t)
    ALL_TIMES[t_id] = 0


def save_to_video(name: str, image_folder: str, fps: int = 4, form: str = "png") -> None:
    os.system(
        r"ffmpeg -r " + str(fps) + " -i " + image_folder + r"/img_%01d."
        + form
        + " -vcodec mpeg4 -y -qscale 0 "
        + str(name)
        + ".mp4"
    )


def get_random_id() -> str:
    return str(np.random.random())[-5:]


def get_rolling_avg(a, k: int = 10):
    s = np.sum(a[:k])
    rol_avg = [s / k]
    for i in range(k, len(a)):
        s += a[i]
        s -= a[i - k]
        rol_avg.append(s / k)
    return np.array(rol_avg)


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #
@tf.function
def ca_loss(
    grids,
    ca: "NeuralCA",
    step_target,
    task_w: float = 100.0,
    count_positive_nrj: bool = True,  # noqa: ARG001
    overflow_w: float = 1e3,
    overflow_cost: bool = True,
):
    out_q = ca.get_q_values(grids)  # (B, 2)
    if overflow_cost:
        overflow = tf.reduce_mean(
            tf.square(tf.clip_by_value(grids, -5.0, 5.0) - grids), axis=[1, 2]
        )
    task_loss = tf.math.reduce_mean(tf.square(out_q - step_target), axis=[1])
    if overflow_cost:
        batch_losses = task_w * task_loss + overflow_w * overflow
    else:
        batch_losses = task_w * task_loss
    return batch_losses


# --------------------------------------------------------------------------- #
# Initial state
# --------------------------------------------------------------------------- #
def get_initial_state(N, size, chan, init_type: str = "zeros"):
    if init_type == "random":
        if N is None:
            return ((np.random.random([size, chan]) - 0.5) * 0.2).astype("float32")
        x = ((np.random.random([N, size, chan]) - 0.5) * 0.2).astype("float32")
    elif init_type == "zeros":
        if N is None:
            return np.zeros([size, chan], dtype="float32")
        x = np.zeros([N, size, chan], dtype="float32")
    return x


def random_choice(l, nb_sample: int):
    if len(l) == 0:
        return []
    samples_idx = np.random.choice(np.arange(len(l)), nb_sample, replace=False)
    return [l[x] for x in list(samples_idx)]


def _wrap_pos(p: int, n: int) -> int:
    r = p % n
    return r + n if r < 0 else r


def discrete_1d_rand(center: int, R: int) -> int:
    off = int(np.random.randint(-R, R + 1))
    return _wrap_pos(center + off, GRID_LEN)


def perturb_position_1d(positions, radius: int = 2, proba_move: float = 1.0):
    out = []
    for p in positions:
        p = int(p)
        if np.random.random() < proba_move:
            out.append(discrete_1d_rand(p, radius))
        else:
            out.append(p)
    return out


# --------------------------------------------------------------------------- #
# Damage (1D segment on the ring, random center & length)
# --------------------------------------------------------------------------- #
@tf.function
def damage_grids(grids):
    """grids: (B, L, C) -> partial random replacement on a random arc."""
    b = tf.shape(grids)[0]
    h = tf.shape(grids)[1]
    c = tf.shape(grids)[2]
    f = tf.cast(h, tf.float32)
    center = tf.random.uniform((b, 1), 0.0, f)  # float in [0, h)
    span = 0.15 * f + 0.15 * f * tf.random.uniform((b, 1), 0.0, 1.0)  # ~[0.15,0.3] * L
    idx = tf.range(0, h, dtype=tf.float32)[None, :]
    dist = tf.abs(
        (idx - center) - tf.round((idx - center) / f) * f
    )  # circular distance
    # toroidal min distance: min(d, h-d) approximated by the expression above
    d2 = dist
    d2 = tf.minimum(d2, f - d2)
    half = 0.5 * span
    inside = tf.cast(d2 < half, tf.float32)[:, :, None]  # (B, h, 1)
    return inside * grids + (1.0 - inside) * tf.random.uniform((b, h, c), -1.0, 1.0)


# --------------------------------------------------------------------------- #
# Batch pool (1D)
# --------------------------------------------------------------------------- #
class BatchPool:
    def __init__(
        self,
        pool_size,
        grid_size,
        nb_chan,
        output_centers,
        input_centers,
        radius,
        batch_size,
        range_nb_hidden_cells=(0, 3),
        damage: bool = False,
        proba_move: float = 1.0,
        move_inputs: bool = True,
        move_outputs: bool = True,
        init_type: str = "random",
    ):
        self.grid_size = grid_size
        self.nb_chan = nb_chan
        self.range_nb_hidden_cells = range_nb_hidden_cells
        self.proba_move_out = proba_move * move_outputs
        self.proba_move_in = proba_move * move_inputs
        self.init_type = init_type
        self.size = pool_size
        self.damage = damage
        self.radius = radius
        self.output_centers = output_centers
        self.input_centers = input_centers
        self.batch_size = batch_size
        self.current_idx = None
        tot = get_initial_state(pool_size * batch_size, grid_size, nb_chan, init_type=self.init_type)
        self.batches = tot.reshape((pool_size, batch_size, grid_size, nb_chan))
        self.batches_output_coo = [
            perturb_position_1d(list(output_centers), radius, self.proba_move_out) for _ in range(pool_size)
        ]
        self.batches_input_coo = [
            perturb_position_1d(list(input_centers), radius, self.proba_move_in) for _ in range(pool_size)
        ]
        self.batches_hidden_inputs = []
        for i in range(len(self.batches_input_coo)):
            nb_hid = np.random.randint(
                range_nb_hidden_cells[0], range_nb_hidden_cells[1] + 1
            )
            hid = random_choice(self.batches_input_coo[i], nb_hid)
            self.batches_hidden_inputs.append(hid)

    def sample(self):
        idx = np.random.randint(self.size)
        self.current_idx = idx
        if self.damage and np.random.random() < 0.5:
            grids = damage_grids(self.batches[idx])
        else:
            grids = self.batches[idx]
        return (
            grids,
            self.batches_output_coo[idx],
            self.batches_input_coo[idx],
            self.batches_hidden_inputs[idx],
        )

    def reinit_and_sample(self):
        idx = np.random.randint(self.size)
        self.current_idx = idx
        self.batches_output_coo[idx] = perturb_position_1d(
            list(self.output_centers), self.radius, self.proba_move_out
        )
        self.batches_input_coo[idx] = perturb_position_1d(
            list(self.input_centers), self.radius, self.proba_move_in
        )
        nb_hid = np.random.randint(
            self.range_nb_hidden_cells[0], self.range_nb_hidden_cells[1] + 1
        )
        hid = random_choice(self.batches_input_coo[idx], nb_hid)
        self.batches_hidden_inputs[idx] = hid
        self.batches[idx] = get_initial_state(
            self.batch_size, self.grid_size, self.nb_chan, init_type=self.init_type
        )
        return (
            self.batches[idx],
            self.batches_output_coo[idx],
            self.batches_input_coo[idx],
            self.batches_hidden_inputs[idx],
        )

    def commit(self, updated_batch):
        ub = updated_batch
        if hasattr(ub, "numpy"):
            ub = ub.numpy()
        self.batches[self.current_idx] = ub
        self.current_idx = None


# --------------------------------------------------------------------------- #
# Cyclic padding 1D for Conv1D valid
# --------------------------------------------------------------------------- #
@tf.function
def cyclic_padding_1d(x, pad: int):
    # x: (B, L, C)
    return tf.concat([x[:, -pad:, :], x, x[:, :pad, :]], axis=1)


@tf.function
def double_ramp(x, A=0.05, B=0.1, C=1):
    x = tf.clip_by_value(x, -2, 2)
    pos = tf.cast(x > 0, tf.float32)
    neg = 1 - pos
    return (0.5 * (C - B) * x + B) * pos + (0.5 * (B - A) * x + B) * neg


# --------------------------------------------------------------------------- #
# Trainable NCA
# --------------------------------------------------------------------------- #
class TrainableNeuralCA:
    def __init__(
        self,
        input_electrodes,
        output_electrodes,
        grid_size: int = GRID_LEN,
        batch_size: int = 16,
        channel_n: int = 6,
        ca_steps_per_sample=(20, 50),
        replace_proba: float = 0.5,
        task_loss_w: float = 100.0,
        grid_pool_size: int = 100,
        learning_rate: float = 1e-2,
        torus_boundaries: bool = True,  # 1D: use ring conv
        repeat_input: int = 1,
        penalize_overflow: bool = False,
        overflow_w: float = 1000.0,
        use_hidden_inputs: bool = False,
        nb_hid_range: tuple = (0, 0),
        perturb_io_pos: bool = False,
        move_rad: int = 0,
        proba_move: float = 1.0,
        add_noise: bool = False,
        damage: bool = False,
    ):
        self.perturb_io_pos = perturb_io_pos
        self.overflow_w = overflow_w
        self.penalize_overflow = penalize_overflow
        self.replace_proba = replace_proba
        self.grid_size = grid_size
        self.ca_nb_channel = channel_n
        self.task_loss_w = task_loss_w
        self.ca_steps_per_sample = ca_steps_per_sample
        self.batch_size = batch_size
        self.repeat_input = repeat_input
        self.loss_history = []
        self.nb_sample_seen = 0

        self.neuralCA = NeuralCA(
            input_electrodes=input_electrodes,
            output_electrodes=output_electrodes,
            custom_input_signal=True,
            batch_size=batch_size,
            size=grid_size,
            channel_n=channel_n,
            bound_values=False,
            value_bounds=None,
            all_cells_alive=True,
            torus_boundaries=torus_boundaries,
            use_hidden_inputs=use_hidden_inputs,
            add_noise=add_noise,
        )
        self.grid_pool = BatchPool(
            grid_pool_size,
            grid_size,
            channel_n,
            output_electrodes,
            input_electrodes,
            move_rad,
            batch_size,
            range_nb_hidden_cells=nb_hid_range,
            damage=damage,
            proba_move=proba_move,
        )
        self.grid_pool_size = grid_pool_size
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

    def load(self, filename, no_json: bool = False) -> None:
        self.neuralCA.load_weights(filename)
        if not no_json and os.path.isfile(filename + ".json"):
            with open(filename + ".json", "r") as f:
                d = json.loads(f.read())
            for k in d:
                setattr(self, k, d[k])
        if hasattr(self.neuralCA, "loss_history"):
            self.neuralCA.loss_history = self.loss_history.copy()

    def save(self, filename) -> None:
        self.neuralCA.save_weights(filename)
        self.loss_history = [float(f) for f in list(self.neuralCA.loss_history)]
        d = self.__dict__.copy()
        d.pop("neuralCA", None)
        d.pop("optimizer", None)
        d.pop("grid_pool", None)
        try:
            with open(filename + ".json", "w") as f:
                f.write(json.dumps(d))
        except (TypeError, OSError) as e:
            print("json save err", e, d)

    @staticmethod
    def _agg_path(weights_path: str) -> str:
        """Companion path for the learned aggregation weights (numpy archive)."""
        return weights_path.replace(".weights.h5", ".agg.npz")

    def save_agg_weights(self, weights_path: str) -> None:
        """Save agg_left / agg_right alongside a .weights.h5 checkpoint."""
        np.savez(
            self._agg_path(weights_path),
            agg_left=self.neuralCA.agg_left.numpy(),
            agg_right=self.neuralCA.agg_right.numpy(),
        )

    def load_agg_weights(self, weights_path: str) -> None:
        """Load agg_left / agg_right from a companion .agg.npz file.

        Silently skips if the companion file does not exist, keeping the current
        values (zeros at init = uniform = original mean behaviour).
        """
        agg_path = self._agg_path(weights_path)
        if os.path.isfile(agg_path):
            data = np.load(agg_path)
            self.neuralCA.agg_left.assign(data["agg_left"])
            self.neuralCA.agg_right.assign(data["agg_right"])

    def fit(self, inputs, teachers, verbose: bool = False, use_batch: bool = False):
        t_init = time.process_time()
        if verbose:
            print("Training ...")
        avg_loss = 0.0
        t1 = time.process_time()
        n = len(inputs)
        for i in range(n):
            self.nb_sample_seen += 1
            step_loss = self.train_one_sample(inputs[i], teachers[i], use_batch)
            if verbose and i % 10 == 0:
                t2 = time.process_time()
                print(
                    f"\r Training: {100 * i / n:.2f} % | Time per sample: {(t2 - t1) / 10:.3f}s | log10 of loss: {float(np.log10(max(step_loss.numpy(), 1e-30))):.3f}   ",
                    end="",
                )
                t1 = time.process_time()
            self.neuralCA.loss_history.append(float(step_loss.numpy()))
            avg_loss += float(step_loss.numpy())
        t_end = time.process_time()
        if verbose:
            print(
                f"Training end in {t_end - t_init:.3f}s. Mean log 10 loss: {np.log10(avg_loss / n + 1e-30):.3f}"
            )
        return avg_loss / n

    def change_to_ca_shape(self, vect, batch: bool = False, is_input: bool = False):
        ca_vect = np.asarray(vect, dtype=np.float32)
        if not batch:
            ca_vect = np.expand_dims(ca_vect, 0)
            ca_vect = np.repeat(ca_vect, self.batch_size, axis=0)
        if is_input:
            ca_vect = ca_vect[:, EULERIAN_PATH_ARR]  # (B,4) -> (B,12)
        return ca_vect

    def train_one_sample(self, input_val, teacher, use_batch: bool = False):
        if not use_batch:
            assert int(input_val.shape[0]) == 4
            assert int(teacher.shape[0]) == 2
            ca_in = self.change_to_ca_shape(input_val, is_input=True)
            ca_targ = self.change_to_ca_shape(teacher)
        else:
            assert int(input_val.shape[0]) == self.batch_size
            assert int(teacher.shape[0]) == self.batch_size
            assert int(input_val.shape[1]) == 4
            assert int(teacher.shape[1]) == 2
            ca_in = self.change_to_ca_shape(input_val, batch=True, is_input=True)
            ca_targ = self.change_to_ca_shape(teacher, batch=True)

        if self.perturb_io_pos:
            if np.random.random() < 0.1:
                grids, out_pos, in_pos, hid = self.grid_pool.reinit_and_sample()
            else:
                grids, out_pos, in_pos, hid = self.grid_pool.sample()
            self.neuralCA.build_io_tensors(
                input_electrodes=in_pos,
                output_electrodes=out_pos,
                hidden_inputs=hid,
                custom_input_signal=True,
            )
        else:
            grids, _, _, _ = self.grid_pool.sample()

        final_grids, loss = self.ca_train_step(ca_in, ca_targ, grids)
        final_grids_np = final_grids.numpy()
        if np.random.random() < self.replace_proba:
            ca_batch_losses = ca_loss(
                final_grids,
                self.neuralCA,
                ca_targ,
                task_w=self.task_loss_w,
                overflow_w=self.overflow_w,
                overflow_cost=self.penalize_overflow,
            )
            ca_batch_losses = ca_batch_losses.numpy()
            worst_ind = int(np.argmax(ca_batch_losses))
            final_grids_np[worst_ind] = get_initial_state(
                None, self.grid_size, self.ca_nb_channel
            )
        self.grid_pool.commit(final_grids_np)
        return loss

    @tf.function
    def run_ca(self, input_val, grids, nb_ca_steps):
        input_v = tf.cast(input_val, tf.float32)
        g = grids
        for _ in tf.range(nb_ca_steps):
            g = self.neuralCA(g, updates=input_v)
        return g

    def run_ca_step_by_step(
        self,
        input_val,
        grids,
        nb_ca_steps,
        conti_damage_proba: float | None = None,
        keep_all_grids: bool = False,
    ):
        input_v = tf.cast(input_val, tf.float32)
        all_g = [grids]
        g = grids
        n = int(nb_ca_steps.numpy()) if hasattr(nb_ca_steps, "numpy") else int(nb_ca_steps)
        for _i in range(n):
            g = self.neuralCA(g, updates=input_v)
            if conti_damage_proba is not None and np.random.random() < conti_damage_proba:
                g = damage_grids(g)
            if keep_all_grids:
                all_g.append(g)
        return g, all_g if keep_all_grids else None

    @tf.function
    def ca_train_step(self, input_val, teacher, grids):
        nb_ca_steps = tf.random.uniform(
            [],
            int(self.ca_steps_per_sample[0]),
            int(self.ca_steps_per_sample[1]) + 1,
            tf.int32,
        )
        # Include agg_left / agg_right so they are updated during DQN training.
        # ca_loss calls get_q_values which uses these variables, so gradients flow.
        _all_w = self.neuralCA.dmodel.weights + [self.neuralCA.agg_left, self.neuralCA.agg_right]
        with tf.GradientTape() as g:
            grids2 = self.run_ca(input_val, grids, nb_ca_steps)
            losses = ca_loss(
                grids2,
                self.neuralCA,
                teacher,
                task_w=self.task_loss_w,
                overflow_w=self.overflow_w,
                overflow_cost=self.penalize_overflow,
            )
            loss = tf.math.reduce_sum(losses)
        grads = g.gradient(loss, _all_w)
        grads = [gr / (tf.norm(gr) + 1e-8) for gr in grads]
        self.optimizer.apply_gradients(zip(grads, _all_w))
        return grids2, loss

    def predict(
        self,
        Xs,
        nb_ca_steps=None,
        sample_from_pool: bool = True,
        use_batch: bool = False,
        return_all_grids: bool = False,
        init_grids=None,
        no_reinit: bool = False,
        conti_damage_proba: float | None = None,
        return_final_grids: bool = False,
    ):
        if nb_ca_steps is None:
            nb_ca_steps = int(
                np.random.randint(self.ca_steps_per_sample[0], self.ca_steps_per_sample[1])
            )
        nb_ca_steps = tf.convert_to_tensor(nb_ca_steps, dtype=tf.int32)
        outputs: list = []
        output_grids: list = []
        step_size = self.batch_size if use_batch else 1
        nxs = len(Xs)
        for i in range(0, nxs, step_size):
            if use_batch:
                ca_input = self.change_to_ca_shape(
                    np.array(Xs[i : i + step_size]), is_input=True, batch=True
                )
            else:
                ca_input = self.change_to_ca_shape(Xs[i], is_input=True)
            if init_grids is not None:
                grids = init_grids
            elif sample_from_pool:
                if self.perturb_io_pos:
                    if np.random.random() < self.replace_proba and not no_reinit:
                        g4 = self.grid_pool.reinit_and_sample()
                    else:
                        g4 = self.grid_pool.sample()
                    _grids, out_p, in_p, hid = g4
                    self.neuralCA.build_io_tensors(
                        input_electrodes=in_p,
                        output_electrodes=out_p,
                        hidden_inputs=hid,
                        custom_input_signal=True,
                    )
                    grids = _grids
                else:
                    grids, _, _, _ = self.grid_pool.sample()
            else:
                grids = get_initial_state(
                    self.batch_size, self.grid_size, self.ca_nb_channel
                )
            if return_all_grids or conti_damage_proba is not None:
                final_grids, all_g = self.run_ca_step_by_step(
                    ca_input, grids, nb_ca_steps, conti_damage_proba, keep_all_grids=return_all_grids
                )
                if not return_all_grids:
                    all_g = None
            else:
                final_grids = self.run_ca(ca_input, grids, nb_ca_steps)
                all_g = None
            if hasattr(final_grids, "numpy"):
                self.grid_pool.commit(final_grids.numpy())
            else:
                self.grid_pool.commit(final_grids)
            if return_all_grids and all_g is not None:
                output_grids.append(all_g)
            elif return_final_grids:
                output_grids.append(final_grids)
            qv = self.neuralCA.get_q_values(final_grids)
            outputs.append(qv.numpy() if hasattr(qv, "numpy") else qv)
        if use_batch:
            outputs = np.reshape(
                np.concatenate([np.array(x) for x in outputs], axis=0), (len(Xs), 2)
            )
        else:
            # one row per Xs, same as Variengien: use first of B parallel grids
            outputs = np.stack([q[0] for q in outputs], axis=0)  # (len(Xs),2)
        if return_final_grids or return_all_grids:
            return outputs, output_grids
        return outputs

    def plot_losses(self, beg: int = 0, avg_on: int = 20, high_bound: float | None = None) -> None:
        self.neuralCA.plot_losses(beg=beg, avg_on=avg_on, high_bound=high_bound)

    def plot_io_signals(
        self,
        nb_step_per_input,
        inputs,
        targets=None,
        plot_log: bool = False,
        add_plot_jitter: bool = False,
        frames=None,
        use_precomputed_frames: bool = False,
        plot_input: bool = True,
    ):
        l, h = (0.95, 1.05) if add_plot_jitter else (1.0, 1.0)
        nb_step = int(nb_step_per_input * len(inputs))
        input_seq = np.repeat(inputs, nb_step_per_input, axis=0)
        input_seq = self.change_to_ca_shape(input_seq, is_input=True)
        if targets is not None:
            target_seq = np.repeat(targets, nb_step_per_input, axis=0)
            target_seq = self.change_to_ca_shape(target_seq, is_input=False)
        x = get_initial_state(
            self.neuralCA.batch_size, self.neuralCA.size, self.neuralCA.channel_n
        )
        out_frames: list = []
        step_losses: list = []
        inp_list = [[] for _ in range(12)]
        out_q: list = []
        for st in range(nb_step):
            if not use_precomputed_frames:
                step_in = input_seq[:, st, :]
                x = self.neuralCA(x, updates=step_in)
            x_np = x.numpy()
            out_frames.append(x_np[0, :, 0].copy())
            if targets is not None:
                tt = target_seq[:, st, :]
                lstep = ca_loss(
                    x,
                    self.neuralCA,
                    tt,
                    task_w=self.task_loss_w,
                    overflow_w=self.overflow_w,
                    overflow_cost=self.penalize_overflow,
                )
                step_losses.append(float(lstep[0].numpy()))
            for kk, pos in enumerate(self.neuralCA.in_cells):
                inp_list[kk].append(float(x_np[0, int(pos), 0]))
            out_q.append(self.neuralCA.get_q_values(x).numpy()[0].copy())
        step_a = np.array(step_losses) if step_losses else None
        if step_a is not None and plot_log:
            step_a = np.log10(np.maximum(step_a, 1e-12))
        out_q = np.array(out_q)
        if targets is not None:
            fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(15, 6))
        else:
            fig, ax0 = plt.subplots(1, 1, figsize=(15, 4))
            ax1 = None
        if step_a is not None and ax1 is not None:
            ax1.plot(step_a, label="loss")
            ax1.set_xlabel("CA step")
            ax1.legend()
        if plot_input:
            for kk in range(12):
                ax0.plot(np.array(inp_list[kk]) * np.random.uniform(l, h), alpha=0.3, label=f"in{kk}")
        for kq in range(2):
            ax0.plot(out_q[:, kq], label=("Q_L" if kq == 0 else "Q_R"), lw=2)
        if targets is not None:
            for kq in range(2):
                ax0.plot(
                    target_seq[0, : out_q.shape[0], kq], ls="--", label=f"target{kq}"
                )
        ax0.legend()
        ax0.set_title("1D NCA I/O")
        fig.tight_layout()
        try:
            plt.show()
        except Exception:
            pass
        return out_frames


# --------------------------------------------------------------------------- #
# Core NeuralCA 1D
# --------------------------------------------------------------------------- #
class NeuralCA(tf.keras.Model):
    def __init__(
        self,
        use_per_cell_fire_rate: bool = False,
        input_electrodes: list | None = None,
        output_electrodes: list | None = None,
        output_visible: bool = True,
        output_alive: bool = False,
        custom_input_signal: bool = False,
        batch_size: int = 8,
        size: int = GRID_LEN,
        channel_n: int = 6,
        fire_rate: float = 0.5,
        first_lay_size: int = 30,
        nn_init: str = "zeros",
        bound_values: bool = False,
        value_bounds: tuple | None = None,
        all_cells_alive: bool = True,
        custom_channel_nb: int = 0,
        enforce_connexity: bool = False,
        energy_as_amplitude: bool = False,
        max_amplitude: float | None = None,
        bound_energy_change: bool = False,
        torus_boundaries: bool = True,
        add_noise: bool = False,
        use_hidden_inputs: bool = False,
    ):
        if input_electrodes is None:
            input_electrodes = [0]
        if output_electrodes is None:
            output_electrodes = [1]
        super().__init__()
        self.energy_as_amplitude = energy_as_amplitude
        self.enforce_connexity = enforce_connexity
        self.bound_values = bound_values
        self.value_bounds = value_bounds
        self.max_amplitude = max_amplitude
        self.bound_energy_change = bound_energy_change
        self.add_noise = add_noise
        self.use_hidden_inputs = use_hidden_inputs
        self.torus_boundaries = torus_boundaries
        self.all_cells_alive = all_cells_alive
        self.use_per_cell_fire_rate = use_per_cell_fire_rate
        self.channel_n = channel_n
        self.fire_rate = fire_rate
        self.size = int(size)
        self.batch_size = int(batch_size)
        self._shape_3d = (batch_size, self.size, channel_n)
        self.shape = tf.constant((batch_size, self.size, channel_n), dtype=tf.int32)
        self.first_lay_size = first_lay_size
        self.loss_history: list = []

        # Learned weighted aggregation over the 6 left / 6 right output cells.
        # Initialized to zeros so softmax gives uniform weights (= plain mean),
        # preserving the original behavior before any training.
        self.agg_left = tf.Variable(
            tf.zeros([len(LEFT_OUT_IDX)], dtype=tf.float32),
            trainable=True,
            name="agg_left",
        )
        self.agg_right = tf.Variable(
            tf.zeros([len(RIGHT_OUT_IDX)], dtype=tf.float32),
            trainable=True,
            name="agg_right",
        )

        ne_in, ne_out = len(input_electrodes), len(output_electrodes)
        # scatter_nd: [batch, pos, channel=0] for the information channel
        self.in_coo_tensor = tf.Variable(
            np.zeros((batch_size * ne_in, 3), np.int32), trainable=False
        )
        self.out_coo_tensor = tf.Variable(
            np.zeros((batch_size * ne_out, 2), np.int32), trainable=False
        )
        sh = (batch_size, self.size, self.channel_n)
        self.cut_io_mask = tf.Variable(np.ones(sh, "float32"), trainable=False)
        self.pos_io_channel = tf.Variable(np.ones(sh, "float32"), trainable=False)
        self.hidden_inputs_mask = tf.Variable(np.ones(sh, "float32"), trainable=False)

        self.custom_in_signal = custom_input_signal
        self.build_io_tensors(
            input_electrodes, output_electrodes, custom_input_signal, output_visible, output_alive
        )
        if nn_init == "zeros":
            init_dense = "zeros"  # kernel_initializer
            initializer_nn = tf.zeros_initializer
        else:
            initializer_nn = tf.initializers.GlorotUniform

        self.dmodel = tf.keras.Sequential(
            [
                Conv1D(
                    20, 3, padding="valid", activation="relu", name="conv1d_1"
                ),
                Conv1D(self.first_lay_size, 1, activation="relu", name="conv1d_2"),
                Conv1D(
                    self.channel_n,
                    1,
                    activation=None,
                    kernel_initializer=initializer_nn,
                    name="conv1d_3",
                ),
            ]
        )
        b0, s0, c0 = (batch_size, self.size, self.channel_n)
        chan_mask = np.zeros((b0, s0, c0), "float32")
        chan_mask[:, :, custom_channel_nb] = 1.0
        self.chan_mask = tf.Variable(tf.convert_to_tensor(chan_mask), trainable=False)
        self.chan_mask_neg = tf.Variable(tf.convert_to_tensor(1.0 - chan_mask), trainable=False)
        en_m = np.zeros((b0, s0, c0), "float32")
        en_m[:, :, 1] = 1.0
        self.energy_mask = tf.Variable(tf.convert_to_tensor(en_m), trainable=False)
        self.energy_mask_neg = tf.Variable(
            tf.convert_to_tensor(1.0 - en_m), trainable=False
        )
        _ = self(
            tf.zeros([batch_size, self.size, self.channel_n]),
            updates=tf.zeros((batch_size * ne_in,)),
        )

    def get_config(self) -> dict:
        return super().get_config()

    def build_io_tensors(
        self,
        input_electrodes,
        output_electrodes,
        custom_input_signal: bool,
        output_visible: bool = True,
        output_alive: bool = False,
        hidden_inputs: list | None = None,
    ):
        b, s, c = self.batch_size, self.size, self.channel_n
        hidden_set = {int(p) for p in (hidden_inputs or [])}
        hmask = np.ones((b, s, c), "float32")
        if hidden_inputs:
            for p in hidden_inputs:
                pp = int(p) if not isinstance(p, (list, tuple)) else int(p[0])
                hmask[:, pp, :] = 0.0
        self.hidden_inputs_mask.assign(tf.convert_to_tensor(hmask, tf.float32))
        self.custom_in_signal = custom_input_signal
        self.nb_in_cells = len(input_electrodes)
        self.nb_out_cells = len(output_electrodes)
        self.in_cells = [int(p) for p in input_electrodes]
        self.out_cells = [int(p) for p in output_electrodes]
        self.output_visible = output_visible
        self.output_alive = output_alive
        in_c: list = []
        for i in range(b):
            for p in self.in_cells:
                p = int(p)
                in_c.append([i, p, 0])  # write only info channel
        self.in_coo_tensor.assign(tf.cast(tf.convert_to_tensor(in_c, dtype=tf.int32), tf.int32))
        out_c: list = []
        for i in range(b):
            for p in self.out_cells:
                p = int(p)
                out_c.append([i, p])
        self.out_coo_tensor.assign(tf.cast(tf.convert_to_tensor(out_c, dtype=tf.int32), tf.int32))
        mask_cut_ch = np.ones((b, s, c), "float32")
        mask_cut_ch[:, :, 2:4] = 0.0
        mask_in = np.ones((b, s, c), "float32")
        for p in self.in_cells:
            p = int(p)
            if p in hidden_set:
                continue
            mask_in[:, p, :] = 0.0
        self.cut_io_mask.assign(tf.convert_to_tensor(mask_in * mask_cut_ch, tf.float32))
        pos = np.zeros((b, s, c), "float32")
        for p in self.in_cells:
            p = int(p)
            if p in hidden_set:
                continue
            pos[:, p, 2] = 1.0
            pos[:, p, 4:] = 1.0
            pos[:, p, 1] = 1.0
            if not custom_input_signal:
                pos[:, p, 0] = 1.0
        if output_visible:
            for p in self.out_cells:
                p = int(p)
                pos[:, p, 3] = 1.0
                pos[:, p, 4:] = 1.0
                if self.output_alive:
                    pos[:, p, 1] = 1.0
        pos = pos * hmask
        self.pos_io_channel.assign(tf.convert_to_tensor(pos, tf.float32))

    @tf.function
    def get_output_cell_states(self, x: tf.Tensor) -> tf.Tensor:
        # x: (B, L, C); gather (B*No, C) -> (B, No, C)
        y = tf.gather_nd(x, self.out_coo_tensor)
        return tf.reshape(y, (self.batch_size, self.nb_out_cells, self.channel_n))

    @tf.function
    def get_q_values(self, x: tf.Tensor) -> tf.Tensor:
        all_out = self.get_output_cell_states(x)
        info = all_out[:, :, 0]  # (B, 12) — channel 0 of each output cell
        left_info = tf.gather(info, LEFT_OUT_TF, axis=1)    # (B, 6)
        right_info = tf.gather(info, RIGHT_OUT_TF, axis=1)  # (B, 6)
        # Learned weighted aggregation: softmax keeps weights positive and summing to 1.
        # At init (agg=zeros) this reduces exactly to plain mean, so behavior is unchanged
        # before any DQN training updates the weights.
        left_w = tf.nn.softmax(self.agg_left)    # (6,)
        right_w = tf.nn.softmax(self.agg_right)  # (6,)
        ql = tf.reduce_sum(left_info * left_w, axis=1, keepdims=True)   # (B, 1)
        qr = tf.reduce_sum(right_info * right_w, axis=1, keepdims=True)  # (B, 1)
        return tf.concat([ql, qr], axis=1)  # (B, 2)

    @tf.function
    def call(
        self,
        x: tf.Tensor,
        updates: tf.Tensor | None = None,
        custom_channel_value: tf.Tensor | None = None,
        step_size: float = 1.0,
    ) -> tf.Tensor:
        return self.get_next_state(
            x, self.cut_io_mask, self.pos_io_channel, self.in_coo_tensor, updates, custom_channel_value, step_size
        )

    @tf.function
    def get_next_state(
        self,
        x: tf.Tensor,
        cut_io_mask: tf.Tensor,
        pos_io_channel: tf.Tensor,
        in_coo_tensor: tf.Tensor,
        updates: tf.Tensor | None = None,
        custom_channel_value: tf.Tensor | None = None,
        step_size: float = 1.0,
    ) -> tf.Tensor:
        if custom_channel_value is not None:
            value_r = tf.reshape(custom_channel_value, (self.size, 1))
            x = x * self.chan_mask_neg + value_r * self.chan_mask
        if self.torus_boundaries:
            x_pad = cyclic_padding_1d(x, 1)
        else:
            x_pad = x
        fr = self.fire_rate
        dx = self.dmodel(x_pad) * float(step_size)
        unif = tf.random.uniform(tf.shape(x[:, :, :1])) <= fr
        unif = tf.cast(unif, tf.float32)
        if self.energy_as_amplitude:
            energy = x[:, :, 1:2]
            _ = energy
            dx = (tf.math.sigmoid(dx) - 0.5) * double_ramp(energy) * 2.0
            if not self.bound_energy_change:
                dx = dx * self.energy_mask_neg
        if self.add_noise:
            dx += 0.01 * tf.random.uniform(tf.shape(dx), -1.0, 1.0)
        x = x + dx * unif
        x = x * cut_io_mask + pos_io_channel
        if self.custom_in_signal and updates is not None:
            upd = tf.reshape(updates, (self.batch_size * self.nb_in_cells,))
            inj = tf.scatter_nd(in_coo_tensor, upd, (self.batch_size, self.size, self.channel_n))
            if self.use_hidden_inputs:
                inj *= self.hidden_inputs_mask
            x = x + inj
        if self.bound_values:
            x = tf.clip_by_value(x, self.value_bounds[0], self.value_bounds[1])  # noqa: SIM102
        if custom_channel_value is not None:
            value_r2 = tf.reshape(custom_channel_value, (self.size, 1))
            x = x * self.chan_mask_neg + value_r2 * self.chan_mask
        return x

    def plot_losses(
        self, beg: int = 0, avg_on: int = 20, high_bound: float | None = None
    ) -> None:
        losses = np.array(self.loss_history[beg:], dtype=np.float64)
        if losses.size == 0:
            return
        m = float(np.min(losses))
        if high_bound is not None:
            losses = np.clip(losses, m, high_bound)
        n = len(losses)
        log_l = np.log10(losses - m + 1) if m < 0 else np.log10(losses + 1e-8)
        ravg = get_rolling_avg(losses, k=avg_on)
        rlog = get_rolling_avg(log_l, k=avg_on)
        rx = np.arange(avg_on // 2, n - avg_on + avg_on // 2 + 1)
        fig, axes = plt.subplots(2, 1, figsize=(12, 10))
        axes[0].plot(losses, label="Loss", marker="x", alpha=0.7, ls="none")
        axes[0].plot(
            rx,
            ravg[avg_on // 2 : len(ravg) - avg_on // 2] if len(ravg) > avg_on else ravg,
            label="Rolling avg",
        )
        axes[0].set_title("Evolution of the loss")
        axes[0].legend()
        axes[1].plot(log_l, label="log10")
        if len(rlog) > 0:
            axes[1].plot(rx, rlog[avg_on // 2 : len(rlog) - avg_on // 2] if len(rlog) > n else rlog, label="roll")
        axes[1].set_title("Log scale")
        axes[1].legend()
        plt.tight_layout()
        plt.show()

    def visualize_ca(self, *args, **kwargs) -> None:  # noqa: ARG002
        raise NotImplementedError("1D NCA: use tensorboard or save numpy traces instead")
