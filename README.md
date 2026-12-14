# PyCPSim

PyCPSim is a pure-Python electromagnetic transient simulator for compact cyber-physical power-system cases.

## Install

```bash
python -m pip install .
```

The runtime depends on NumPy, SciPy, pandas, and Matplotlib.

## Quick start

```bash
pycpsim examples                            # list the bundled examples
pycpsim examples GfmInfiniteBusStep -o gfm  # copy one into ./gfm (without -o: ./GfmInfiniteBusStep)
pycpsim validate gfm
pycpsim run gfm --scenario baseline
```

The three bundled examples are `GfmInfiniteBusStep`, `IEEE14BusFault`, and `WSCC9BusHybridIsland`; in a source checkout they are also under `pycpsim/examples/`, so `pycpsim run pycpsim/examples/WSCC9BusHybridIsland --scenario with_secondary` works there as it is.

`pycpsim run CASE` takes a case package directory or a single grid `.json` file. Its options: `--scenario NAME` picks the scenario, `--t-stop SECONDS` sets the run length, `--out-dir DIR` sets the output directory (default `outputs/run`), `--no-traces` and `--no-plots` leave out `traces.csv` or the plots, and `--no-progress` hides the progress bar. `pycpsim run --help` lists them.

## Case packages

A case directory contains `grid.json` and, optionally, `information.json` (for the information layer), `simulation.json`, `scenarios/` (requires `information.json`), and `README.md`. `grid.json` has `Basic` (`Fs`, `Fbase`), `Advance` (`DiscretizationTheta`), `Bus` (`BusNo`, `BusType`, `Voltage`, `Theta`, `PLi`, `QLi`, and PV `Qmin`/`Qmax`), `NetworkLine` (`FromBus`, `ToBus`, `R`, `wL`, `wC`, `G`, `TurnsRatio`), and `Device` (`BusNo`, `Type`, `P`, `Q`, `Para`, and for Types 1 and 21 an optional `S_rated`: the rated capacity, in system per unit, that dispatch AGC/AVC counts; see below).

The supported device types are:

| Type | Name | Main parameters |
|---|---|---|
| 1 | synchronous machine with excitation and governor | `X`, `R`, `Xd`, `Xd1`, `Xd2`, `Td1`, `Td2`, `Xq`, `Xq1`, `Xq2`, `Tq1`, `Tq2`, `H`, `D`, AVR and governor gains/time constants |
| 11 | grid-following converter | `wLf`, `R`, `f_pll`, `f_tau_pll`, `f_i_dq` |
| 21 | grid-forming converter | `wLf`, `Rf`, `wCf`, `wLc`, `Rc`, `Xov`, `Dw`, `f_droop`, `f_v_dq`, `f_i_dq`, `Dv`, `f_qdroop` |
| 33 | aggregated controllable load | no device parameters; `P` is the initial load power |
| 40 | three-phase bus fault | `Ron`, `Roff`, `t_fault`, `t_clear`, `ClearMode` |
| 90 | infinite source | no parameters |

`information.json` defines dispatch nodes, stations, device assignments, per-layer communication latencies and command send rates, the report rates of stations and devices, the controllers' measurement sampling (`measurement`), station secondary-control and dispatch AGC/AVC settings (`control.station_secondary`, `control.dispatch`), and `protection.saturation_enabled` (off by default), which turns on the controller limiters and anti-windup of Types 1, 11, and 21. `simulation.json` contains `t_stop`, optional `seed`, and `theta`.

### Measurement: the controllers' ADC and sampling rate

`measurement.adc_default` in `information.json` sets how every device controller samples its local measurements: the port voltage and current, and for Type 21 also its filter-capacitor voltage and filter-inductor current, each sampled in the stationary alpha-beta frame before the controller turns it into its dq frame.

```json
"measurement": {
  "adc_default": {"sample_every_n_steps": 10, "quantization_step": 0.001, "delay_steps": 2, "noise_std": 0.0005}
}
```

| Key | Default | Meaning |
|---|---|---|
| `sample_every_n_steps` | 1 | h: the simulation rate is h times the controllers' sampling rate (multirate control, below) |
| `quantization_step` | 0 | each sampled value is rounded to a multiple of this step (per unit); 0 leaves it unrounded |
| `delay_steps` | 0 | the controller works with the sample taken this many samples earlier (a sample is h steps); until that many samples exist it holds the first one |
| `noise_std` | 0 | standard deviation (per unit) of the Gaussian noise added to each sampled value; each device draws from its own generator, seeded with `seed` plus its bus number, so a run repeats exactly |

With the defaults the ADC is ideal, and the controllers see the exact values.

Multirate control: with h > 1 the network and the devices' electrical states advance every simulation step, while each controller samples and updates only on every h-th step (steps 0, h, 2h, ...) and holds what it computed in between (zero-order hold). On a sampling step the controller's states advance over the whole sampling period, h steps, at once (their derivatives are scaled by h); between samples they keep their values, and the controller keeps the measurements, the command and the outputs it passes to the electrical stage (for Types 11 and 21 the converter voltage reference) from that step. Only the live terminal voltage enters each step. Which states and outputs these are is part of each device type's declaration (`DeviceSpec.control_states` and `held_control_outputs`): the excitation and governor states of Type 1, the current-loop and PLL states of Type 11, and the current-, voltage-, droop- and frequency-loop states of Type 21.

### Dispatch AGC/AVC

`control.dispatch` in `information.json` turns on automatic generation and voltage control at each dispatch node. On every dispatch command round (`network.dispatch.command_send_hz`) a dispatch node takes the latest reports of its healthy stations (a station is healthy when it has a device report) and forms the system frequency f_sys and voltage V_sys, averages over those stations weighted by their available active and reactive capacity (with no capacity to weigh by, the quantity is not measured and its term below does not act), and the totals P_sys and Q_sys of their measured output. It then sets

P_ref = P_sch + agc_gain · db(f_ref − f_sys),  Q_ref = Q_sch + avc_gain · db(V_ref − V_sys),

where db removes the deadband and the schedules P_sch and Q_sch default to P_sys and Q_sys, so zero gains hold the present output. The change P_ref − P_sys is shared among the healthy stations with active capacity, and Q_ref − Q_sys among those that take a Q target, by one rule: each station's target is its present output plus λ times its participation factor, clipped to its bounds, with the one λ that makes the targets add up to the change (or come as near as the bounds allow, every station then on a bound). A station's bounds are its `station_p_limits` or `station_q_limits` and its ramp rate times the dispatch command period around its present output; so the share a bound cuts off goes to the other stations in proportion to their factors. A station dominated by voltage-controlled devices receives `v_ref_pu` as their voltage reference instead of a Q target (without `v_ref_pu`, dispatch leaves voltage alone: no AVC term and no voltage reference): one whose devices taking a voltage reference (Type 1) have at least the rating of those taking a Q target (Type 21). An unhealthy station is left out of all of this: dispatch sends it no target, so its devices run on their own setpoints. Each station shares its targets out to its devices that accept dispatch (Types 1 and 21), weighted by `control.station_secondary.participation_factors` (else by their initial P reference) and within the device limits and ramp rates set there; station secondary control and scheduled device commands act after it.

```json
"control": {
  "dispatch": {
    "enabled": true,
    "agc_gain": 2.0,
    "avc_gain": 1.0,
    "v_ref_pu": 1.03,
    "frequency_deadband_hz": 0.001,
    "station_participation_factors": {"station.bus.1": 1.0, "station.bus.2": 1.2},
    "station_p_limits": {"station.bus.2": [0.0, 1.6]},
    "station_ramp_limits": {"default": 1.0}
  }
}
```

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | when off, a dispatch node only forwards the scheduled device commands |
| `f_ref_hz` | the case's `Fbase` | f_ref |
| `v_ref_pu` | none | V_ref, also the voltage reference sent to voltage-controlled stations; required when `avc_gain` is not 0 |
| `p_schedule`, `q_schedule` | P_sys, Q_sys | P_sch and Q_sch, per unit |
| `agc_gain`, `avc_gain` | 0 | K_AGC (pu/Hz) and K_AVC (pu/pu) |
| `frequency_deadband_hz`, `voltage_deadband_pu` | 0 | the deadbands of db |
| `station_participation_factors` | the station's capacity | a station's relative share, ≥ 0, one number for both P and Q; a station not named uses its capacity on each channel, and named and unnamed stations compare by these numbers as they are; 0 leaves a station out of dispatch (no targets, no voltage reference) while it still counts in f_sys, V_sys, P_sys and Q_sys |
| `station_p_limits`, `station_q_limits` | none | `[min, max]` of a station's P or Q target, per unit; either may be `null` |
| `station_ramp_limits` | none | the largest change, ≥ 0, of a station's P and of its Q target from its present output, per unit per second |

Station maps are keyed by station id, with a `"default"` entry for the stations not named; any other key is an error. A device's rating is its `S_rated` or, without it, the apparent power of its power-flow operating point, and it rates both P and Q; a device at zero output therefore has no rating and takes part in dispatch only with an `S_rated`. A station's active capacity is the sum of the ratings of its devices that accept dispatch, and its reactive capacity that of those taking a Q target (Type 21; Type 1 takes a voltage reference), none for a voltage-controlled station. The measured output of the other devices is a fixed part of their station's total.

A scenario `scenarios/<name>.json` can contain a `description`, a `device_command_schedule`, an `information` block that overrides the `network`, `measurement`, `control`, or `protection` blocks of `information.json` (for example `"information": {"protection": {"saturation_enabled": true}}`), and a `simulation` block that overrides `t_stop` or `seed`. A `device_command_schedule` entry names its device by `device_id` or by `bus` and `type`, gives the time `t_s`, and sets only command fields that device type accepts: `p_ref`, `v_ref`, `enable`, and `curtailment` for Type 1; `p_ref`, `q_ref`, `enable`, and `curtailment` for Type 21; `p_ref`, `enable`, and `curtailment` for Type 33; Type 11 takes no commands. `pycpsim validate` reports any other field. `pycpsim run` takes the scenario named by `--scenario`; without it, a case with one scenario or with one named `baseline` runs that scenario, and a case without `scenarios/` runs the `information.json` settings as they are.

Every run writes `traces.csv`, `summary.json`, and four plots: `frequencies.png` (device frequencies) and `voltage_a.png`, `voltage_b.png`, `voltage_c.png` (device terminal voltages by phase). Traces always include device frequency, terminal voltage abc, device active/reactive power, and information-layer command values when information mode is active.

## Adding a device type

`pycpsim.extension` exports what a new device type needs. A `DeviceSpec` declares the names of its states, inputs, outputs and parameters; `device_function` registers the plain functions that read and write those names (`inputs`, `derivatives` or the two stages `control` and `electrical`, and `outputs`); a block class built on `ContractDevice` and `ModelAdvanceBlock` gives the power-flow operating point in `equilibrium`; and `register_device_type` makes the type's `Type` code usable in `grid.json`. `pycpsim/examples/custom_device.py` is a complete example, a PLL-synchronised current source:

```python
from pycpsim.examples import custom_device

custom_device.register()  # grid.json devices can now use "Type": 9001
```

`report_current` and `report_frequency` in the `DeviceSpec` name the states a run records as the device's port current and frequency; a type without a frequency state `w` declares `has_frequency_state=False`. A type joins the information layer when its class sets `control_enabled = True`: it then also derives from `ControlCapableDevice` and `PortCurrentLocalAdcMixin` (which measures its port voltage and current for its controller), returns its default `DeviceCommand` from `device_command`, and lists the `commands` it accepts; the options of `register_device_type` say whether station secondary control may adjust it and whether it takes part in dispatch AGC/AVC (`accepts_dispatch`). A type with the two stages `control` and `electrical` can name its controller states in `control_states` and the control-stage outputs the electrical stage reads in `held_control_outputs`, so that a sampled controller (`sample_every_n_steps` > 1) holds them between samples.

## The paper's experiments

The three examples are the paper's three experiments: `GfmInfiniteBusStep` is experiment 1 (a GFM converter on an infinite bus, active-power command stepped at 2.0 s), `IEEE14BusFault` is experiment 2 (a three-phase fault cleared at current zero crossings), and `WSCC9BusHybridIsland` is experiment 3, whose scenarios `primary_only` and `with_secondary` compare primary control alone with station secondary control.

## License

BSD-3-Clause. Copyright (c) 2026 Qiliang Jiang.
