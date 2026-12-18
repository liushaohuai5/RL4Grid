"""N-0 DCP environment for explicitly certified contiguous profile windows.

Actions specify generator-level PG, commitment, start commands and the three
reserve allocations. Angles follow DCPF, without a balancing/slack adjustment.
Invalid actions end the episode without mutating physical state. Forecasts,
AC, contingencies and arbitrary-policy feasibility are outside this contract.
"""

import copy
import numpy as np
from .verification_policy import (
    POWER_TOLERANCE_MW,
    verification_policy,
    require_verification_policy,
)
from .rolling_uc import temporal_limits
from .temporal_state import initialize, advance, obligations, TemporalState
from .reserve_constraints import reserve_data
from .external_injections import verify_external_witness
from .reserve_paths import pending_paths
from .dcp_linear import DCPLinearSolver
from .trajectory_validation import validate_records


class CertifiedDCPEnvironment:
    def __init__(
        self,
        model,
        loads,
        reactive_loads,
        renewable,
        records,
        start_index,
        main_transitions,
        include_tail=False,
    ):
        self.model = model
        self.loads = np.asarray(loads)
        self.qloads = np.asarray(reactive_loads)
        self.renewable = np.asarray(renewable)
        self.start_index = int(start_index)
        self.main_transitions = int(main_transitions)
        self.limits = temporal_limits(model)
        self.products = reserve_data(model)["products"]
        self.linear = DCPLinearSolver(model)
        self.reference = []
        if callable(records):
            records = records(self.linear)

        def keep_actions():
            for row in records:
                self.reference.append(
                    {
                        k: np.asarray(row[k]).copy()
                        for k in ["pg", "commitment", "commands", "reserve_delta"]
                    }
                )
                yield row

        self.validation = validate_records(
            model,
            keep_actions(),
            self.loads,
            self.renewable,
            self.start_index,
            self.main_transitions,
            self.linear.angles,
        )
        if len(self.reference) != len(self.loads) or not self.validation["valid"]:
            raise ValueError("uncertified episode: " + str(self.validation))
        require_verification_policy(self.validation.get("explicit_verification_policy"))
        self.verification_policy = verification_policy()
        self.end_offset = (
            len(self.reference) - 1 if include_tail else self.main_transitions
        )
        self.state = None
        self.history = []
        self.done = True
        self.binding = None
        self.action_schema = dict(
            pg=(model.ng,),
            commitment=(model.ng,),
            commands=(model.ng,),
            reserve_delta=(len(self.products), model.ng),
            powers="MW",
            command_timing="issued at next frame; matures after declared delay",
        )

    @classmethod
    def from_library(
        cls, library, task_id, include_tail=False, *, expected_sha256=None
    ):
        from .dataset import load

        return load(library, task_id, include_tail, expected_sha256)

    def _observation(self):
        offset = self.state.index - self.start_index
        return dict(
            index=self.state.index,
            **self.state.arrays(),
            load_p=self.loads[offset].copy(),
            load_q=self.qloads[offset].copy(),
            renewable_available=self.renewable[offset].copy(),
            remaining_main_steps=max(self.main_transitions - offset, 0),
            gen_ids=self.model.gen_ids.copy(),
            bus_ids=self.model.bus_ids.copy(),
        )

    def reset(self, seed=None, options=None):
        row = self.reference[0]
        self.state = initialize(
            self.start_index, row["commitment"], row["pg"], self.limits
        )
        self.history = [
            dict(
                index=self.start_index,
                positive_load=np.maximum(self.loads[0], 0.0),
                reserve_delta=row["reserve_delta"][0].copy(),
            )
        ]
        self.done = False
        return self._observation(), dict(
            validated_reference=True,
            binding=copy.deepcopy(self.binding),
            scope="N-0 DCP, declared reserve scenarios and temporal constraints",
        )

    def reference_action(self):
        if self.done:
            raise RuntimeError("reset required or episode already ended")
        offset = self.state.index - self.start_index + 1
        if offset > self.end_offset:
            raise RuntimeError("no next certified frame")
        r = self.reference[offset]
        return dict(
            pg=r["pg"].copy(),
            commitment=r["commitment"].copy(),
            commands=r["commands"].copy(),
            reserve_delta=r["reserve_delta"][0].copy(),
        )

    def step(self, action):
        if self.done:
            raise RuntimeError("reset required or episode already ended")
        offset = self.state.index - self.start_index + 1
        index = self.start_index + offset
        previous = self.state
        n = self.model
        available = np.maximum(n.case["uc_available"], n.case["initial_commitment"])[
            n.gen_ids
        ]
        try:
            pg = np.asarray(action["pg"], float)
            u = np.asarray(action["commitment"])
            cmd = np.asarray(action.get("commands", np.zeros(n.ng, int)))
            delta = np.asarray(action["reserve_delta"], float)
            if (
                delta.shape != (len(self.products), n.ng)
                or not np.isfinite(delta).all()
            ):
                raise ValueError("invalid reserve allocation")
            candidate = advance(
                previous, u, pg, self.limits, cmd, tolerance=POWER_TOLERANCE_MW
            )
            theta = self.linear.angles(n.cg @ pg + n.rhs(self.loads[offset]))
            angles = []
            for j, p in enumerate(self.products):
                sign = 1.0 if p["direction"] == "up" else -1.0
                stress = self.loads[offset] + sign * p["fraction"] * np.maximum(
                    self.loads[offset], 0.0
                )
                angles.append(
                    self.linear.angles(n.cg @ (pg + sign * delta[j]) + n.rhs(stress))
                )
            w = dict(
                pg=pg,
                commitment=u,
                theta=theta,
                reserve_delta=delta[None],
                reserve_theta=np.array([angles]),
            )
            checks = verify_external_witness(
                n, self.loads[offset], self.renewable[offset], w
            )
            if not checks["valid"]:
                raise ValueError("physical or reserve violation: " + str(checks))
            for item in pending_paths(self.history, index, self.products):
                stress = self.loads[offset] + item["load_delta"]
                p = pg + item["delta"]
                th = self.linear.angles(n.cg @ p + n.rhs(stress))
                check = n.verify(
                    stress, th, p, u, mw_tol=POWER_TOLERANCE_MW, availability=available
                )
                if not check["valid"]:
                    raise ValueError(
                        "outstanding reserve delivery violation: " + str(check)
                    )
                counter = TemporalState(
                    previous.index,
                    previous.commitment,
                    previous.pg + item["previous_delta"],
                    previous.on_age,
                    previous.off_age,
                    previous.startup_remaining,
                )
                advance(counter, u, p, self.limits, cmd, tolerance=POWER_TOLERANCE_MW)
        except (ValueError, KeyError, IndexError) as error:
            self.done = True
            return (
                self._observation(),
                -1.0,
                True,
                False,
                dict(valid=False, reason=str(error), state_mutated=False),
            )
        self.state = candidate
        if offset <= self.main_transitions:
            self.history.append(
                dict(
                    index=index,
                    positive_load=np.maximum(self.loads[offset], 0.0),
                    reserve_delta=delta.copy(),
                )
            )
        self.history = [r for r in self.history if index - r["index"] < 4]
        self.done = offset >= self.end_offset
        duty = obligations(self.state, self.limits)
        closed = (
            not self.history
            and all(
                not np.any(v > 0) for k, v in duty.items() if k != "startup_remaining"
            )
            and not np.any(self.state.startup_remaining >= 0)
        )
        return (
            self._observation(),
            0.0,
            False,
            self.done,
            dict(
                valid=True,
                terminal_obligations_closed=closed,
                remaining_obligations=duty,
                pending_reserve_origins=len(self.history),
                curtailment_mw=float(
                    self.renewable[offset].sum() - pg[n._renewable_local_ids()].sum()
                ),
            ),
        )

    def get_snapshot(self):
        if self.state is None:
            raise RuntimeError("reset required")
        return copy.deepcopy(
            dict(
                end_offset=self.end_offset,
                state=self.state,
                history=self.history,
                done=self.done,
                binding=self.binding,
            )
        )

    def restore(self, snapshot):
        if (
            snapshot.get("end_offset") != self.end_offset
            or snapshot["binding"] != self.binding
        ):
            raise ValueError("snapshot belongs to another certified window")
        state = snapshot["state"]
        if not self.start_index <= state.index <= self.start_index + self.end_offset:
            raise ValueError("snapshot index outside episode")
        self.state = copy.deepcopy(state)
        self.history = copy.deepcopy(snapshot["history"])
        self.done = bool(snapshot["done"])
        return self._observation()

    def close(self):
        self.done = True
