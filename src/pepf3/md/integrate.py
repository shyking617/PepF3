import time
import math
import os
from functools import partial

import numpy as np
import jax
import jax.numpy as jnp

from .thermostats import get_thermostat
from .barostats import get_barostat
from .colvars import setup_colvars
from .spectra import initialize_ir_spectrum

from .utils import load_dynamics_restart, get_restart_file,optimize_fire2, us
from .parallel import GraphParallelism
from .spatial import spatial_plan
from .initial import load_model, load_system_data, initialize_preprocessing


def initialize_dynamics(simulation_parameters, fprec, rng_key, *, output_keys=None, devices=None):
    """Build the integrator. By default each step returns all model outputs.

    Pass multiple local JAX devices to partition the force calculation of one
    trajectory. The default uses the current JAX device.
    """
    ### LOAD MODEL
    model = load_model(simulation_parameters)
    parallel = None
    if devices is not None and len(devices) > 1:
        parallel = GraphParallelism(devices, model._graphs_properties)
        print(f"# Single-trajectory graph parallelism on {len(devices)} devices: {devices}")
    model_energy_unit = us.get_multiplier(model.energy_unit)

    ### Get the coordinates and species from the xyz file
    system_data, conformation = load_system_data(simulation_parameters, fprec)
    system_data["model_energy_unit"] = model_energy_unit
    system_data["model_energy_unit_str"] = model.energy_unit

    ### FINISH BUILDING conformation
    do_restart = os.path.exists(get_restart_file(system_data))
    if do_restart:
        ### RESTART FROM PREVIOUS DYNAMICS
        restart_data = load_dynamics_restart(system_data)
        print("# RESTARTING FROM PREVIOUS DYNAMICS")
        model.preproc_state = restart_data["preproc_state"]
        conformation["coordinates"] = restart_data["coordinates"]
    else:
        restart_data = {}

    ### INITIALIZE PREPROCESSING
    preproc_state, conformation = initialize_preprocessing(
        simulation_parameters, model, conformation, system_data
    )

    minimize = simulation_parameters.get("xyz_input/minimize", False)
    """@keyword[pepf3-md] xyz_input/minimize
    Perform energy minimization before dynamics.
    Default: False
    """
    if minimize and not do_restart:
        assert system_data["nreplicas"] == 1, "Minimization is only supported for single replica systems"
        model.preproc_state = preproc_state
        convert = us.KCALPERMOL / model_energy_unit
        nat = system_data["nat"]
        def energy_force_fn(coordinates):
            inputs = {**conformation, "coordinates": coordinates}
            e, f, _ = model.energy_and_forces(
                **inputs, gpu_preprocessing=True
            )
            e = float(e[0]) * convert / nat
            f = np.array(f) * convert
            return e, f
        tol = simulation_parameters.get("xyz_input/minimize_ftol", 1e-1/us.KCALPERMOL)*us.KCALPERMOL
        """@keyword[pepf3-md] xyz_input/minimize_ftol
        Force tolerance for minimization.
        Default: 0.1 kcal/mol/Å
        """
        minimize_steps = int(simulation_parameters.get("xyz_input/minimize_steps", 10000))
        """@keyword[pepf3-md] xyz_input/minimize_steps
        Maximum number of FIRE minimization steps.
        Default: 10000
        """
        if minimize_steps <= 0:
            raise ValueError("xyz_input/minimize_steps must be positive")
        print(f"# Minimizing initial configuration with RMS force tolerance = {tol:.1e} kcal/mol/A")
        conformation["coordinates"], success = optimize_fire2(
            conformation["coordinates"],
            energy_force_fn,
            atol=tol,
            Nmax=minimize_steps,
            max_disp=0.02,
        )
        if success:
            print("# Minimization successful")
        else:
            print("# Warning: Minimization failed, continuing with last configuration")
        # write the minimized coordinates as an xyz file
        from ..utils.io import write_xyz_frame
        with open(system_data["name"]+".opt.xyz", "w") as f:
            write_xyz_frame(f, system_data["symbols"],np.array(conformation["coordinates"]),cell=conformation.get("cells", None))
        print("# Minimized configuration written to", system_data["name"]+".opt.xyz")
        preproc_state = model.preproc_state
        conformation = model.preprocessing.process(preproc_state, conformation)
        system_data["initial_coordinates"] = np.array(conformation["coordinates"]).copy()

    ### get dynamics parameters
    dt = simulation_parameters.get("dt")
    """@keyword[pepf3-md] dt
    Integration time step. Required parameter.
    Type: float, Required
    """
    dt2 = 0.5 * dt
    mass = system_data["mass"]
    densmass = system_data["totmass_Da"] * (us.MOL/us.CM**3)
    nat = system_data["nat"]
    dtm = jnp.asarray(dt / mass[:, None], dtype=fprec)
    ek_avg = 0.5 * nat * system_data["kT"] * np.eye(3)

    nreplicas = system_data.get("nreplicas", 1)
    nbeads = system_data.get("nbeads", None)
    if nbeads is not None:
        nreplicas = nbeads
        dtm = dtm[None, :, :]

    ### INITIALIZE DYNAMICS STATE
    system = {"coordinates": conformation["coordinates"]}
    dyn_state = {
        "istep": 0,
        "dt": dt,
        "pimd": nbeads is not None,
        "preproc_state": preproc_state,
        "start_time_ps": restart_data.get("simulation_time_ps", 0.),
    }
    gradient_keys = ["coordinates"]
    thermo_updates = []

    ### INITIALIZE THERMOSTAT
    thermostat_rng, rng_key = jax.random.split(rng_key)
    (
        thermostat,
        thermostat_post,
        thermostat_state,
        initial_vel,
        dyn_state["thermostat_name"],
        ekin_instant,
    ) = get_thermostat(simulation_parameters, dt, system_data, fprec, thermostat_rng,restart_data)
    do_thermostat_post = thermostat_post is not None
    if do_thermostat_post:
        thermostat_post, post_state = thermostat_post
        dyn_state["thermostat_post_state"] = post_state

    assert ekin_instant in ["B", "O"], "ekin_instant must be 'B' or 'O'"

    system["thermostat"] = thermostat_state
    system["vel"] = restart_data.get("vel", initial_vel).astype(fprec)

    ### PBC
    pbc_data = system_data.get("pbc", None)
    if pbc_data is not None:
        ### INITIALIZE BAROSTAT
        barostat_key, rng_key = jax.random.split(rng_key)
        thermo_update_ensemble, variable_cell, barostat_state = get_barostat(
            thermostat, simulation_parameters, dt, system_data, fprec, barostat_key,restart_data
        )
        estimate_pressure = variable_cell or pbc_data["estimate_pressure"]
        system["barostat"] = barostat_state
        system["cell"] = conformation["cells"][0]
        if estimate_pressure:
            pressure_o_weight = simulation_parameters.get("pressure_o_weight", 1.0)
            """@keyword[pepf3-md] pressure_o_weight
            Weight factor for mixing middle (O) and outer time step kinetic energies in pressure estimator.
            Default: 1.0
            """
            assert (
                0.0 <= pressure_o_weight <= 1.0
            ), "pressure_o_weight must be between 0 and 1"
            gradient_keys.append("strain")
        print("# Estimate pressure: ", estimate_pressure)
    else:
        estimate_pressure = False
        variable_cell = False

        def thermo_update_ensemble(x, v, system):
            v, thermostat_state = thermostat(v, system["thermostat"])
            return x, v, {**system, "thermostat": thermostat_state}

    dyn_state["estimate_pressure"] = estimate_pressure
    dyn_state["variable_cell"] = variable_cell
    thermo_updates.append(thermo_update_ensemble)

    if estimate_pressure:
        use_average_Pkin = simulation_parameters.get("use_average_Pkin", False)
        """@keyword[pepf3-md] use_average_Pkin
        Use time-averaged kinetic energy for pressure estimation instead of instantaneous values.
        Default: False
        """
        is_qtb = dyn_state["thermostat_name"].endswith("QTB")
        if is_qtb and use_average_Pkin:
            raise ValueError(
                "use_average_Pkin is not compatible with QTB thermostat, please set use_average_Pkin to False"
            )


    ### ENERGY ENSEMBLE
    ensemble_key = simulation_parameters.get("etot_ensemble_key", None)
    """@keyword[pepf3-md] etot_ensemble_key
    Key for energy ensemble calculation. Enables computation of ensemble weights.
    Default: None
    """

    ### COLVARS
    colvars_definitions = simulation_parameters.get("colvars", None)
    """@keyword[pepf3-md] colvars
    Collective variables definitions for enhanced sampling or monitoring.
    Default: None
    """
    use_colvars = colvars_definitions is not None
    if use_colvars:
        colvars_calculators, colvars_names = setup_colvars(colvars_definitions)
        dyn_state["colvars"] = colvars_names

    ### IR SPECTRUM
    do_ir_spectrum = simulation_parameters.get("ir_spectrum", False)
    """@keyword[pepf3-md] ir_spectrum
    Calculate infrared spectrum from molecular dipole moment time series.
    Default: False
    """
    assert isinstance(do_ir_spectrum, bool), "ir_spectrum must be a boolean"
    if do_ir_spectrum:
        is_qtb = dyn_state["thermostat_name"].endswith("QTB")
        model_ir, ir_state, save_dipole, ir_post = initialize_ir_spectrum(
            simulation_parameters, system_data, fprec, dt, is_qtb
        )
        dyn_state["ir_spectrum"] = ir_state

    ### BUILD GRADIENT FUNCTION
    parallel_atoms = simulation_parameters.get("parallel_atoms", True)
    """@keyword[pepf3-md] parallel_atoms
    Shard PERCET atom updates and specialize the fixed composition of one
    multi-device trajectory. Disable if changing conditioning labels mid-run.
    Default: True
    """
    if parallel is not None and parallel_atoms:
        parallel.prepare_atoms(model, conformation)
        if parallel.atom_plan is not None:
            print("# Parallel PERCET atom updates with fixed composition")
    from ..inference.md import md_gradient

    backend = simulation_parameters.get("inference_backend", "auto")
    """@keyword[pepf3-md] inference_backend
    Select auto, jax or cuda for fixed-composition mean energy and force inference.
    Default: auto
    """
    energy_and_gradient = md_gradient(
        model, conformation, backend,
        eligible=(parallel is None and nbeads is None and not estimate_pressure
                  and not do_ir_spectrum and ensemble_key is None
                  and output_keys is not None and not output_keys),
    )
    accelerated = energy_and_gradient is not None
    if not accelerated:
        energy_and_gradient = model.get_gradient_function(
            *gradient_keys, jit=parallel is None or parallel.atom_plan is None, variables_as_input=True
        )

    ### COLLECT THERMO UPDATES
    if len(thermo_updates) == 1:
        thermo_update = thermo_updates[0]
    else:

        def thermo_update(x, v, system):
            for update in thermo_updates:
                x, v, system = update(x, v, system)
            return x, v, system

    ### RING POLYMER INITIALIZATION
    if nbeads is not None:
        cay_correction = simulation_parameters.get("cay_correction", True)
        """@keyword[pepf3-md] cay_correction
        Use Cayley propagator for ring polymer molecular dynamics instead of standard propagation.
        Default: True
        """
        omk = system_data["omk"]
        eigmat = system_data["eigmat"]
        cayfact = 1.0 / (4.0 + (dt * omk[1:, None, None]) ** 2) ** 0.5
        if cay_correction:
            axx = jnp.asarray(2 * cayfact)
            axv = jnp.asarray(dt * cayfact)
            avx = jnp.asarray(-dt * cayfact * omk[1:, None, None] ** 2)
        else:
            axx = jnp.asarray(np.cos(omk[1:, None, None] * dt2))
            axv = jnp.asarray(np.sin(omk[1:, None, None] * dt2) / omk[1:, None, None])
            avx = jnp.asarray(-omk[1:, None, None] * np.sin(omk[1:, None, None] * dt2))

        coordinates = conformation["coordinates"].reshape(nbeads, -1, 3)
        eigx = jnp.zeros_like(coordinates).at[0].set(coordinates[0])
        system["coordinates"] = eigx

    ###############################################
    ### DEFINE UPDATE FUNCTION
    @jax.jit
    def update_conformation(conformation, system):
        x = system["coordinates"]
        if nbeads is not None:
            x = jnp.einsum("in,n...->i...", eigmat, x).reshape(nbeads * nat, 3) * (
                nbeads**0.5
            )
        conformation = {**conformation, "coordinates": x}
        if variable_cell:
            conformation["cells"] = system["cell"][None, :, :].repeat(nreplicas, axis=0)



        return conformation

    ###############################################
    ### DEFINE INTEGRATION FUNCTIONS
    def integrate_A_half(x0, v0):
        if nbeads is None:
            return x0 + dt2 * v0, v0

        # update coordinates and velocities of a free ring polymer for a half time step
        eigx_c = x0[0] + dt2 * v0[0]
        eigv_c = v0[0]
        eigx = x0[1:] * axx + v0[1:] * axv
        eigv = x0[1:] * avx + v0[1:] * axx

        return (
            jnp.concatenate((eigx_c[None], eigx), axis=0),
            jnp.concatenate((eigv_c[None], eigv), axis=0),
        )

    @jax.jit
    def integrate(system):
        x = system["coordinates"]
        v = system["vel"] + dtm * system["forces"]
        x, v = integrate_A_half(x, v)
        x, v, system = thermo_update(x, v, system)
        x, v = integrate_A_half(x, v)

        return {**system, "coordinates": x, "vel": v}

    ###############################################
    ### DEFINE OBSERVABLE FUNCTION
    # Only the force evaluation needs a partitioned view of the graph.
    # Return global quantities to the integrator, including strain derivatives.
    observables_jit = jax.jit
    if parallel is not None:
        observables_jit = partial(jax.jit, out_shardings=parallel.replicated)
        if parallel.atom_plan is not None and devices[0].platform == "gpu":
            # Let XLA schedule asynchronous collectives around independent
            # PERCET kernels. Limit these options to the GPU force executable.
            observables_jit = partial(observables_jit, compiler_options={
                "xla_gpu_enable_latency_hiding_scheduler": True,
                "xla_gpu_all_gather_combine_threshold_bytes": 16 << 20,
                "xla_gpu_all_reduce_combine_threshold_bytes": 16 << 20,
            })

    @observables_jit
    def compute_observables(system, conformation):
        ### POTENTIAL ENERGY AND FORCES
        if parallel is None:
            epot, de, out = energy_and_gradient(model.variables, conformation)
        else:
            epot, de, out = parallel.evaluate(energy_and_gradient, model.variables, conformation)
            epot, de = parallel.synchronize((epot, de))
            out["total_energy"] = epot
            out.update({"dEd_" + k: v for k, v in de.items()})
        out["forces"] = -de["coordinates"]
        epot = epot / model_energy_unit
        de = {k: v / model_energy_unit for k, v in de.items()}
        forces = -de["coordinates"]

        if nbeads is not None:
            ### PROJECT FORCES ONTO POLYMER NORMAL MODES
            forces = jnp.einsum(
                "in,i...->n...", eigmat, forces.reshape(nbeads, nat, 3)
            ) * (1.0 / nbeads**0.5)


        system = {
            **system,
            "epot": jnp.mean(epot),
            "forces": forces,
            "energy_gradients": de,
        }

        ### KINETIC ENERGY
        v = system["vel"]
        if ekin_instant == "B":
            v = v + 0.5 * dtm * forces

        if nbeads is None:
            corr_kin = system["thermostat"].get("corr_kin", 1.0)
            # ek = 0.5 * jnp.sum(mass[:, None] * v**2) / state_th.get("corr_kin", 1.0)
            ek = (0.5 / nreplicas / corr_kin) * jnp.sum(
                mass[:, None, None] * v[:, :, None] * v[:, None, :], axis=0
            )
        else:
            ek_c = 0.5 * jnp.sum(
                mass[:, None, None] * v[0, :, :, None] * v[0, :, None, :], axis=0
            )
            ek = ek_c - 0.5 * jnp.sum(
                system["coordinates"][1:, :, :, None] * forces[1:, :, None, :],
                axis=(0, 1),
            )
            system["ek_c"] = jnp.trace(ek_c)

        system["ek"] = jnp.trace(ek)
        system["ek_tensor"] = ek

        if estimate_pressure:
            if use_average_Pkin:
                ek = ek_avg
            elif pressure_o_weight != 1.0:
                v = system["vel"] + 0.5 * dtm * system["forces"]
                if nbeads is None:
                    corr_kin = system["thermostat"].get("corr_kin", 1.0)
                    # ek = 0.5 * jnp.sum(mass[:, None] * v**2) / state_th.get("corr_kin", 1.0)
                    ek = (0.5 / nreplicas / corr_kin) * jnp.sum(
                        mass[:, None, None] * v[:, :, None] * v[:, None, :], axis=0
                    )
                else:
                    ek_c = 0.5 * jnp.sum(
                        mass[:, None, None] * v[0, :, :, None] * v[0, :, None, :],
                        axis=0,
                    )
                    ek = ek_c - 0.5 * jnp.sum(
                        system["coordinates"][1:, :, :, None] * forces[1:, :, None, :],
                        axis=(0, 1),
                    )
                b = pressure_o_weight
                ek = (1.0 - b) * ek + b * system["ek_tensor"]

            vir = jnp.mean(de["strain"], axis=0)
            system["virial"] = vir
            out["virial_tensor"] = vir * model_energy_unit

            volume = jnp.abs(jnp.linalg.det(system["cell"]))
            Pres =  ek*(2./volume)  - vir/volume
            system["pressure_tensor"] = Pres
            system["pressure"] = jnp.trace(Pres) * (1.0 / 3.0)
            if variable_cell:
                density = densmass / volume
                system["density"] = density
                system["volume"] = volume

        if ensemble_key is not None:
            kT = system_data["kT"]
            dE = (
                jnp.mean(out[ensemble_key], axis=0) / model_energy_unit - system["epot"]
            )
            system["ensemble_weights"] = -dE / kT

        if "total_dipole" in out:
            if nbeads is None:
                system["total_dipole"] = out["total_dipole"][0]
            else:
                system["total_dipole"] = jnp.mean(out["total_dipole"], axis=0)

        if use_colvars:
            coords = system["coordinates"].reshape(-1, nat, 3)[0]
            colvars = {}
            for colvar_name, colvar_calc in colvars_calculators.items():
                colvars[colvar_name] = colvar_calc(coords)
            system["colvars"] = colvars

        if output_keys is not None:
            out = {key: out[key] for key in output_keys}
        return system, out

    if parallel is None or parallel.atom_plan is None:
        update_observables = compute_observables
    else:
        # The first evaluation adds forces and observables to the state. Pass
        # only the original inputs so subsequent steps reuse its compiled JIT.
        state_keys = tuple(system)

        def update_observables(system, conformation):
            inputs = {key: system[key] for key in state_keys}
            updated, out = compute_observables(inputs, conformation)
            return {**system, **updated}, out

    ###############################################
    ### IR SPECTRUM
    if do_ir_spectrum:
        # @jax.jit
        # def update_dipole(ir_state,system,conformation):
        #     def mumodel(coords):
        #         out = model_ir._apply(model_ir.variables,{**conformation,"coordinates":coords})
        #         if nbeads is None:
        #             return out["total_dipole"][0]
        #         return out["total_dipole"].sum(axis=0)
        #     dmudqmodel = jax.jacobian(mumodel)

        #     dmudq = dmudqmodel(conformation["coordinates"])
        #     # print(dmudq.shape)
        #     if nbeads is None:
        #         vel = system["vel"].reshape(-1,1,nat,3)[0]
        #         mudot = (vel*dmudq).sum(axis=(1,2))
        #     else:
        #         dmudq = dmudq.reshape(3,nbeads,nat,3)#.mean(axis=1)
        #         vel = (jnp.einsum("in,n...->i...", eigmat, system["vel"]) *  nbeads**0.5
        #         )
        #         # vel = system["vel"][0].reshape(1,nat,3)
        #         mudot = (vel[None,...]*dmudq).sum(axis=(1,2,3))/nbeads

        #     ir_state = save_dipole(mudot,ir_state)
        #     return ir_state
        @jax.jit
        def update_conformation_ir(conformation, system):
            conformation = {
                **conformation,
                "coordinates": system["coordinates"].reshape(-1, nat, 3)[0],
                "natoms": jnp.asarray([nat]),
                "batch_index": jnp.asarray([0] * nat),
                "species": jnp.asarray(system_data["species"].reshape(-1, nat)[0]),
            }
            if variable_cell:
                conformation["cells"] = system["cell"][None, :, :]
                conformation["reciprocal_cells"] = jnp.linalg.inv(system["cell"])[
                    None, :, :
                ]
            return conformation

        @jax.jit
        def update_dipole(ir_state, system, conformation):
            if model_ir is not None:
                out = model_ir._apply(model_ir.variables, conformation)
                q = out.get("charges", jnp.zeros(nat)).reshape((-1, nat))
                dip = out.get("dipoles", jnp.zeros((nat, 3))).reshape((-1, nat, 3))
            else:
                q = system.get("charges", jnp.zeros(nat)).reshape((-1, nat))
                dip = system.get("dipoles", jnp.zeros((nat, 3))).reshape((-1, nat, 3))
            if nbeads is not None:
                q = jnp.mean(q, axis=0)
                dip = jnp.mean(dip, axis=0)
                vel = system["vel"][0]
                pos = system["coordinates"][0]
            else:
                q = q[0]
                dip = dip[0]
                vel = system["vel"].reshape(-1, nat, 3)[0]
                pos = system["coordinates"].reshape(-1, nat, 3)[0]

            if pbc_data is not None:
                cell_reciprocal = (
                    conformation["cells"][0],
                    conformation["reciprocal_cells"][0],
                )
            else:
                cell_reciprocal = None

            ir_state = save_dipole(
                q, vel, pos, dip.sum(axis=0), cell_reciprocal, ir_state
            )
            return ir_state

    ###############################################
    ### GRAPH UPDATES

    nblist_verbose = simulation_parameters.get("nblist_verbose", False)
    """@keyword[pepf3-md] nblist_verbose
    Print verbose information about neighbor list updates and reallocations.
    Default: False
    """
    nblist_stride = int(simulation_parameters.get("nblist_stride", -1))
    """@keyword[pepf3-md] nblist_stride
    Number of steps between full neighbor list rebuilds. Auto-calculated from skin if <= 0.
    Default: -1
    """
    nblist_warmup_time = simulation_parameters.get("nblist_warmup_time", -1.0)
    """@keyword[pepf3-md] nblist_warmup_time
    Time period for neighbor list warmup before using skin updates.
    Default: -1.0
    """
    nblist_warmup = int(nblist_warmup_time / dt) if nblist_warmup_time > 0 else 0
    nblist_skin = simulation_parameters.get("nblist_skin", -1.0)
    """@keyword[pepf3-md] nblist_skin
    Neighbor list skin distance for efficient updates (in Angstroms).
    Default: -1.0
    """
    if nblist_skin > 0:
        if nblist_stride <= 0:
            ## reference skin parameters at 300K (from Tinker-HP)
            ##   => skin of 2 A gives you 40 fs without complete rebuild
            t_ref = 40.0 /us.FS # FS
            nblist_skin_ref = 2.0  # A
            nblist_stride = int(math.floor(nblist_skin / nblist_skin_ref * t_ref / dt))
        print(
            f"# nblist_skin: {nblist_skin:.2f} A, nblist_stride: {nblist_stride} steps, nblist_warmup: {nblist_warmup} steps"
        )

    if nblist_skin <= 0:
        nblist_stride = 1

    dyn_state["nblist_countdown"] = 0
    dyn_state["print_skin_activation"] = nblist_warmup > 0

    spatial = None
    capacity = None
    spatial_neighbors = simulation_parameters.get("spatial_neighbors", True)
    """@keyword[pepf3-md] spatial_neighbors
    Use cell lists for eligible fixed-cell CUDA or multi-device simulations.
    Default: True
    """
    if spatial_neighbors and (parallel is not None or accelerated) and not variable_cell:
        spatial = spatial_plan(parallel, model.preprocessing.layers, conformation, nblist_skin)
        if spatial is not None:
            capacity = spatial.initial_capacity
            print(f"# Spatial cell list: grid={spatial.grid}, capacity={capacity}")

    update_skin = model.preprocessing.update_skin
    if (
        accelerated
        and nblist_skin > 0
        and "minimum_image" in conformation.get("flags", {})
        and "cells" in conformation
        and len(conformation["cells"]) == 1
        and not model.preprocessing.layers[1].remove_hydrogens
    ):
        from ..inference.md import fused_skin

        box = np.asarray(conformation["cells"][0])
        update_skin = partial(fused_skin, diagonal=np.array_equal(box, np.diag(np.diag(box))))

    @partial(jax.jit, static_argnums=(0, 3))
    def advance_and_rebuild(preproc_state, system, conformation, cell_capacity):
        system = integrate(system)
        conformation = update_conformation(conformation, system)
        if spatial is not None:
            conformation = spatial.rebuild(conformation, cell_capacity)
            return system, update_skin(conformation)
        return system, model.preprocessing.process(preproc_state, conformation)

    @jax.jit
    def advance_and_update_skin(system, conformation):
        system = integrate(system)
        conformation = update_conformation(conformation, system)
        return system, update_skin(conformation)

    def advance_with_skin(system, conformation):
        system, conformation = advance_and_update_skin(system, conformation)
        system, out = update_observables(system, conformation)
        overflow = None
        if accelerated:
            overflow = conformation["graph"]["overflow"] | conformation["graph_embed"]["overflow"]
        return system, conformation, out, overflow

    # Only fuse these calls on one device. Otherwise the force partition can
    # propagate into the global prefix sums used to compact the neighbor list,
    # turning a linear scan into a quadratic reduce-window.
    if parallel is None:
        advance_with_skin = jax.jit(advance_with_skin)

    def step(istep, dyn_state, system, conformation, force_preprocess=False):
        nonlocal capacity
        dyn_state = {**dyn_state, "istep": dyn_state["istep"] + 1}
        nblist_countdown = dyn_state["nblist_countdown"]
        if nblist_countdown <= 0 or force_preprocess or (istep < nblist_warmup):
            ### FULL NBLIST REBUILD
            dyn_state["nblist_countdown"] = nblist_stride - 1
            preproc_state = dyn_state["preproc_state"]
            system, conformation = advance_and_rebuild(
                preproc_state, system, conformation, capacity
            )
            preproc_state, state_up, conformation, overflow = (
                model.preprocessing.check_reallocate(preproc_state, conformation)
            )
            dyn_state["preproc_state"] = preproc_state
            if spatial is not None and overflow:
                # check_reallocate has already reconstructed the exact graph on
                # the host. Increase bin capacity before the next GPU rebuild.
                capacity = max(capacity, spatial.capacity(conformation))
            if parallel is not None and overflow:
                conformation = jax.device_put(conformation, parallel.replicated)
            if nblist_verbose and overflow:
                print("step", istep, ", nblist overflow => reallocating nblist")
                print("size updates:", state_up)

            if do_ir_spectrum and model_ir is not None:
                conformation_ir = model_ir.preprocessing.process(
                    dyn_state["preproc_state_ir"],
                    update_conformation_ir(dyn_state["conformation_ir"], system),
                )
                (
                    dyn_state["preproc_state_ir"],
                    _,
                    dyn_state["conformation_ir"],
                    overflow,
                ) = model_ir.preprocessing.check_reallocate(
                    dyn_state["preproc_state_ir"], conformation_ir
                )

            system, out = update_observables(system, conformation)

        else:
            ### SKIN UPDATE
            if dyn_state["print_skin_activation"]:
                if nblist_verbose:
                    print(
                        "step",
                        istep,
                        ", end of nblist warmup phase => activating skin updates",
                    )
                dyn_state["print_skin_activation"] = False

            dyn_state["nblist_countdown"] = nblist_countdown - 1
            system, conformation, out, overflow = advance_with_skin(system, conformation)
            if accelerated and bool(overflow):
                # The integrator has advanced once. Repair forces at this position
                # before the next kick, without advancing the thermostat again.
                state, _, conformation, _ = model.preprocessing.check_reallocate(
                    dyn_state["preproc_state"], conformation
                )
                dyn_state["preproc_state"] = state
                dyn_state["nblist_countdown"] = 0
                system, out = update_observables(system, conformation)
            if do_ir_spectrum and model_ir is not None:
                dyn_state["conformation_ir"] = model_ir.preprocessing.update_skin(
                    update_conformation_ir(dyn_state["conformation_ir"], system)
                )

        ## END OF STEP UPDATES
        if do_thermostat_post:
            system["thermostat"], dyn_state["thermostat_post_state"] = thermostat_post(
                system["thermostat"], dyn_state["thermostat_post_state"]
            )

        if do_ir_spectrum:
            ir_state = update_dipole(
                dyn_state["ir_spectrum"], system, dyn_state["conformation_ir"]
            )
            dyn_state["ir_spectrum"] = ir_post(ir_state)

        return dyn_state, system, conformation, out

    ###########################################################

    print("# Computing initial energy and forces")

    conformation = update_conformation(conformation, system)
    # initialize IR conformation
    if do_ir_spectrum and model_ir is not None:
        dyn_state["preproc_state_ir"], dyn_state["conformation_ir"] = (
            model_ir.preprocessing(
                model_ir.preproc_state,
                update_conformation_ir(conformation, system),
            )
        )

    if parallel is not None:
        system, conformation = jax.device_put((system, conformation), parallel.replicated)
    system, _ = update_observables(system, conformation)

    return step, update_conformation, system_data, dyn_state, conformation, system
