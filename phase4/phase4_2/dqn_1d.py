"""
Deep Q-Network + 1D NCA (Phase 4.2).

Vendored from SelfOrgControl/NCA_DQN.py: gymnasium API + 1D NCA.
"""

from __future__ import annotations

import os
import random
from collections import deque

import numpy as np
import tensorflow as tf

from .cartpole_env_1d import CartPoleEnvContiReward1D
from .nca_1d import (
    GRID_LEN,
    INPUT_CELL_POSITIONS,
    OUTPUT_CELL_POSITIONS,
    TrainableNeuralCA,
)


class DQNAgent1D:
    def __init__(
        self,
        cyclic_boundary: bool = False,
        auto_reset: bool = False,
        show_arrows: bool = True,
        checkpoint_dir: str = ".",
        checkpoint_eval_episodes: int = 5,
    ):
        self.checkpoint_dir = checkpoint_dir
        self.env = CartPoleEnvContiReward1D(
            cyclic_boundary=cyclic_boundary,
            auto_reset=auto_reset,
            show_arrows=show_arrows,
        )
        self.state_size = int(self.env.observation_space.shape[0])
        self.action_size = int(self.env.action_space.n)
        self.EPISODES = 1_000_000
        self.max_len_memory = 50_000
        self.memory: deque = deque(maxlen=self.max_len_memory)
        self.use_batch_training = True
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.999
        self.batch_size = 128
        self.train_start = 1000
        self.nb_replay = 0
        self.in_factors = np.array([2.0, 0.25, 4.0, 0.15], dtype=np.float32)
        self.out_factor = 0.01
        self.file_name = "cartpole-dqn-NeuralCA-1D_replay_"
        self.cur_state = None

        lr = 5e-3
        lr_sched = tf.keras.optimizers.schedules.PiecewiseConstantDecay(
            [1000, 10_000], [lr, lr * 0.1, lr * 0.001]
        )
        self.model = TrainableNeuralCA(
            input_electrodes=INPUT_CELL_POSITIONS,
            output_electrodes=OUTPUT_CELL_POSITIONS,
            grid_size=GRID_LEN,
            batch_size=16,
            channel_n=6,
            ca_steps_per_sample=(50, 60),
            replace_proba=0.01,
            task_loss_w=0.5,
            grid_pool_size=100,
            learning_rate=lr_sched,
            repeat_input=1,
            torus_boundaries=True,
            penalize_overflow=True,
            overflow_w=1e2,
            use_hidden_inputs=True,
            perturb_io_pos=False,
            add_noise=False,
            damage=True,
            nb_hid_range=(0, 0),
            move_rad=0,
            proba_move=0.0,
        )
        s0, _ = self.env.reset()
        self.cartpole_states: list = [s0] * 10
        self.max_env_it = 2
        self.longest_run = 0.0
        self.checkpoint_eval_episodes = max(1, int(checkpoint_eval_episodes))
        self.losses: list = []
        self.best_model_name: str = ""

    def remember(self, state, action, reward, next_state, done) -> None:
        self.memory.append(
            {
                "state": state,
                "action": int(action),
                "reward": float(reward),
                "next_state": next_state,
                "done": bool(done),
            }
        )
        if len(self.memory) > self.train_start and self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def act(self, state) -> int:
        if float(np.random.random()) <= self.epsilon:
            return int(random.randrange(self.action_size))
        pred = self.model.predict(
            (np.asarray(state, dtype=np.float32) * self.in_factors)
        ) / self.out_factor
        return int(np.argmax(np.array(pred, dtype=np.float32), axis=1).flat[0])

    def replay(self) -> None:
        if len(self.memory) < self.train_start:
            return
        minibatch = random.choices(self.memory, k=min(len(self.memory), self.batch_size))
        state = np.zeros((self.batch_size, self.state_size), dtype=np.float32)
        next_state = np.zeros((self.batch_size, self.state_size), dtype=np.float32)
        action, reward, done = [], [], []
        for i in range(self.batch_size):
            state[i] = minibatch[i]["state"]
            action.append(int(minibatch[i]["action"]))
            reward.append(float(minibatch[i]["reward"]))
            next_state[i] = minibatch[i]["next_state"]
            done.append(bool(minibatch[i]["done"]))

        predictions = (
            self.model.predict(state * self.in_factors, use_batch=True) / self.out_factor
        )
        target = np.array(predictions, copy=True, dtype=np.float32)
        target_next = self.model.predict(
            next_state * self.in_factors, use_batch=True
        ) / self.out_factor
        for i in range(self.batch_size):
            if done[i]:
                target[i, action[i]] = reward[i]
            else:
                target[i, action[i]] = reward[i] + self.gamma * float(
                    np.amax(target_next[i])
                )
        if self.use_batch_training:
            state_ = np.reshape(
                state, (self.batch_size // self.model.batch_size, self.model.batch_size, self.state_size)
            )
            target_ = np.reshape(
                target, (self.batch_size // self.model.batch_size, self.model.batch_size, 2)
            )
        else:
            state_, target_ = state, target
        state_ = state_ * self.in_factors
        target_ = target_ * self.out_factor
        loss = self.model.fit(
            state_, target_, verbose=False, use_batch=self.use_batch_training
        )
        self.losses.append(loss)
        if self.nb_replay % 10 == 0:
            sc, sc_std, nb_t, nb_t_std = self.test(
                render=False, verbose=0, nb_episode=self.checkpoint_eval_episodes
            )
            # nb_t is now the mean duration over checkpoint_eval_episodes episodes,
            # making checkpoint selection far less sensitive to a single lucky episode.
            if self.longest_run < nb_t:
                fname = (
                    self.file_name
                    + str(self.nb_replay)
                    + "_score_"
                    + str(float(np.round(sc, 4)))
                    + "_"
                    + str(int(nb_t))
                    + "_it.weights.h5"
                )
                self.best_model_name = os.path.join(self.checkpoint_dir, fname)
                print("New high score, model saved to " + self.best_model_name)
                self.model.neuralCA.dmodel.save_weights(self.best_model_name)
                self.model.save_agg_weights(self.best_model_name)
                self.longest_run = nb_t
            mloss = float(np.mean(self.losses)) if self.losses else 1.0
            print(
                (
                    f"\rReplay #{self.nb_replay} | Epsilon: {self.epsilon:.3f} | log10 loss: {np.log10(mloss+1e-20):.2f} | "
                    f"Test score: {sc:.2f}±{sc_std:.1f} | Mean dur: {nb_t:.1f}±{nb_t_std:.1f} | "
                    f"Best mean dur: {self.longest_run:.1f}   "
                ),
                end="",
            )
            self.losses = []
        self.EPISODES -= 1
        self.nb_replay += 1

    def load(self, name: str) -> None:
        self.model.load(name)
        self.model.load_agg_weights(name)

    def save(self, name: str) -> None:
        self.model.save(name)

    def run(self) -> None:
        mep = int(self.env._max_episode_steps)
        while self.EPISODES > 0:
            rd_id = random.randint(0, len(self.cartpole_states) - 1)
            s_from_pool = self.cartpole_states[rd_id]
            self.env.reset()
            self.env.set_state(s_from_pool)
            st = s_from_pool
            state = np.reshape(st, [1, self.state_size])
            done = False
            i = 0
            while not done and i < self.max_env_it:
                a = int(self.act(state))
                nxt, reward, term, trunc, _ = self.env.step(a)
                next_state = np.reshape(nxt, [1, self.state_size])
                done = bool(term or trunc)
                if (not done) or (i == mep - 1):
                    r2 = float(reward)
                else:
                    r2 = -100.0
                self.remember(state, a, r2, next_state, done)
                state = next_state
                i += 1
            if done:
                obs, _ = self.env.reset()
                self.cartpole_states[rd_id] = np.array(obs, dtype=np.float32).reshape(-1)
            else:
                self.cartpole_states[rd_id] = np.array(np.squeeze(state, axis=0), dtype=np.float32)
            self.replay()

    def test(
        self,
        render: bool = True,  # noqa: ARG002 — no display env
        render_mode: str | None = None,  # noqa: ARG002
        nb_episode: int = 1,
        fix_nb_step: int = -1,
        random_action_proba=None,
        verbose: int = 1,
        conti_damage_proba: float | None = None,
        return_sensors: bool = False,
    ):
        if verbose and verbose > 0:
            print("----------------- Begin testing (1D NCA) -----------------")
        S: list = []
        mean_it: list = []
        sensors: list = []
        for e in range(nb_episode):
            s0, _ = self.env.reset()
            state = np.reshape(s0, [1, self.state_size])
            done = False
            i = 0
            tot_score = 0.0
            while ((not done and fix_nb_step == -1) or (i < fix_nb_step and fix_nb_step != -1)):
                if conti_damage_proba is not None:
                    pr, _ = self.model.predict(
                        state * self.in_factors,
                        conti_damage_proba=conti_damage_proba,
                        return_all_grids=True,
                        no_reinit=True,
                    )
                else:
                    pr = self.model.predict(
                        state * self.in_factors,
                        conti_damage_proba=conti_damage_proba,
                        return_all_grids=False,
                    )
                a = int(np.argmax(np.asarray(pr).reshape(-1)))
                if random_action_proba is not None:
                    if float(np.random.random()) < float(random_action_proba):
                        a = int(np.random.randint(0, 2))
                nxt, reward, term, trunc, _ = self.env.step(a)
                if return_sensors:
                    sensors.append(np.ravel(nxt) * self.in_factors)
                tot_score += float(reward)
                state = np.reshape(nxt, [1, self.state_size])
                i += 1
                if (term or trunc) and fix_nb_step == -1 and verbose and verbose > 0:
                    print("Test #{}, score: {:.5f}, duration: {}".format(e, tot_score, i))
                done = bool(term or trunc)
            S.append(tot_score)
            mean_it.append(i)
        # Do not close self.env: replay() calls test() while training the same env.
        if return_sensors:
            return float(np.mean(S)), float(np.std(S)), float(np.mean(mean_it)), float(np.std(mean_it)), sensors
        return float(np.mean(S)), float(np.std(S)), float(np.mean(mean_it)), float(np.std(mean_it))
