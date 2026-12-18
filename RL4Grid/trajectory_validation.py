"""Read-only replay of contiguous, state-carrying dispatch certificates."""

import numpy as np
from .verification_policy import POWER_TOLERANCE_MW, verification_policy
from .rolling_uc import temporal_limits
from .temporal_state import initialize, advance, obligations, TemporalState
from .external_injections import verify_external_witness
from .reserve_constraints import reserve_data
from .reserve_paths import pending_paths


def validate_records(
    model,
    records,
    loads,
    renewable,
    start_index,
    main_transitions,
    angle_solver,
    require_closed=True,
):
    """Independent of optimizer rows, UC search restrictions and solver status.

    The angle callback performs a linear DCPF, never a feasibility LP. Raw
    branch equations and all physical inequalities are reconstructed afterward.
    """
    limits = temporal_limits(model)
    products = reserve_data(model)["products"]
    available = np.maximum(
        model.case["uc_available"], model.case["initial_commitment"]
    )[model.gen_ids]
    state = None
    history = []
    count = 0
    activation_checks = 0
    starts = 0
    stops = 0
    maxima = {}
    energy_available = 0.0
    energy_used = 0.0
    methods = {}
    result = dict(
        valid=False,
        steps=0,
        full_original_network=True,
        continuous_indices=True,
        baseline_ramps=True,
        start_commands_and_delay=True,
        minimum_up_down=True,
        snapshot_reserve_products=True,
        joint_baseline_activation_paths=True,
        terminal_obligations_closed=False,
        main_transitions=main_transitions,
        explicit_verification_policy=verification_policy(),
    )
    try:
        for record in records:
            offset = count
            index = start_index + offset
            if int(record["index"]) != index:
                raise ValueError("missing, duplicate or reordered index")
            if offset >= len(loads):
                raise ValueError("certificate outside real source context")
            if (
                np.max(
                    np.abs(np.asarray(record.get("negative_pd_adjustment", 0.0))),
                    initial=0.0,
                )
                > 1e-9
            ):
                raise ValueError(
                    "fixed-negative-PD trajectory contains an external adjustment"
                )
            w = {
                k: np.asarray(record[k])
                for k in ["pg", "commitment", "theta", "reserve_delta", "reserve_theta"]
            }
            if w["reserve_delta"].shape != (1, len(products), model.ng):
                raise ValueError("invalid reserve vector dimensions")
            commands = np.asarray(record["commands"])
            previous = state
            if state is None:
                if np.any(commands != 0):
                    raise ValueError(
                        "initialization cannot issue ignored start commands"
                    )
                state = initialize(index, w["commitment"], w["pg"], limits)
            else:
                starts += int(np.sum((state.commitment == 0) & (w["commitment"] == 1)))
                stops += int(np.sum((state.commitment == 1) & (w["commitment"] == 0)))
                state = advance(
                    state,
                    w["commitment"],
                    w["pg"],
                    limits,
                    commands,
                    tolerance=POWER_TOLERANCE_MW,
                )
            check = verify_external_witness(model, loads[offset], renewable[offset], w)
            if not check["valid"]:
                raise ValueError(
                    "snapshot physical/reserve/renewable check failed: " + str(check)
                )
            for name, value in check["checks"].items():
                if name != "valid" and isinstance(value, (float, int)):
                    maxima[name] = max(maxima.get(name, 0.0), value)
            if previous is not None:
                for item in pending_paths(history, index, products):
                    pg = w["pg"] + item["delta"]
                    stress = loads[offset] + item["load_delta"]
                    theta = angle_solver(model.cg @ pg + model.rhs(stress))
                    physical = model.verify(
                        stress,
                        theta,
                        pg,
                        w["commitment"],
                        mw_tol=POWER_TOLERANCE_MW,
                        availability=available,
                    )
                    if not physical["valid"]:
                        raise ValueError(
                            "activation network/generator check failed: "
                            + str(physical)
                        )
                    counter = TemporalState(
                        previous.index,
                        previous.commitment,
                        previous.pg + item["previous_delta"],
                        previous.on_age,
                        previous.off_age,
                        previous.startup_remaining,
                    )
                    advance(
                        counter,
                        w["commitment"],
                        pg,
                        limits,
                        commands,
                        tolerance=POWER_TOLERANCE_MW,
                    )
                    activation_checks += 1
            if offset <= main_transitions:
                history.append(
                    dict(
                        index=index,
                        positive_load=np.maximum(loads[offset], 0.0),
                        reserve_delta=w["reserve_delta"][0].copy(),
                    )
                )
                if offset > 0:
                    energy_available += float(np.sum(renewable[offset])) / 12.0
                    energy_used += (
                        float(np.sum(w["pg"][model._renewable_local_ids()])) / 12.0
                    )
            history = [entry for entry in history if index - entry["index"] < 4]
            method = str(record.get("method", "unspecified"))
            methods[method] = methods.get(method, 0) + 1
            count += 1
        if state is None:
            raise ValueError("empty trajectory")
        duty = obligations(state, limits)
        closed = (
            not history
            and all(
                not np.any(v > 0) for k, v in duty.items() if k != "startup_remaining"
            )
            and not np.any(state.startup_remaining >= 0)
        )
        if require_closed and count < main_transitions + 5:
            raise ValueError("missing 24h interval or reserve response tail")
        if require_closed and not closed:
            raise ValueError(
                "terminal startup/up/down or reserve obligation unfinished"
            )
        result.update(
            valid=True,
            terminal_obligations_closed=closed,
            last_index=state.index,
            final_state=state.arrays(),
            maximum_residuals=maxima,
            starts=starts,
            stops=stops,
            reserve_activation_checks=activation_checks,
            methods=methods,
            renewable_available_mwh=energy_available,
            renewable_used_mwh=energy_used,
            curtailment_fraction=(
                0.0 if energy_available <= 1e-12 else 1 - energy_used / energy_available
            ),
        )
    except (ValueError, IndexError, KeyError) as error:
        result.update(reason=str(error), failed_index=start_index + count)
    result["steps"] = count
    return result
