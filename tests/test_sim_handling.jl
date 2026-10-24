### Simulation handling tests
###
### The (re-)starting machinery everything else relies on. All of it is SpeedyWeather-version dependent.
###         - 1) Restart through disk is bit-exact (store -> load -> restart_from! == continuing)
###         - 2) Negative control: without force_reinitialize! the result differs
###         - 3) Slow reservoirs, clock and scaling survive restart_from! and perturb_grid_field!
###         - 4) Perturbation lands and survives (step-dimension regression)
###         - 5) spinup_leapfrog! == SW's own run!
###         - 6) run! leaves the state unscaled, initialize! rescales it

@isdefined(SG) || include("setup.jl")





@testset "simulation handling" begin

    radius = PrimitiveWetModel(SG).planet.radius
    N, k   = 12, 5                                      # total steps, restart step



    ### 1) Restart through disk is bit-exact
    #   The raw data / rollout pipeline stores a state right after force_reinitialize! (generate_raw_data)
    #   and later restarts from it with restart_from! (rollout_weather, online training).
    tmp = mktempdir()

    # Continuous run: k steps, re-linearize and store (as generate_raw_data does), N-k further steps
    sim_a = restarted_sim(oblw(); total_steps = 2N)
    NL.sim_timesteps!(sim_a, k)
    NL.force_reinitialize!(sim_a)
    NL.save(SpeedyWeather.materialize_views(sim_a.variables); dir = tmp, file = "state_k.jld2")
    NL.sim_timesteps!(sim_a, N - k)

    # Restarted run: load the stored state into a simulation that was elsewhere, run N-k steps
    state_k = NL.load(; dir = tmp, file = "state_k.jld2")
    sim_b   = restarted_sim(oblw(); season = 7, total_steps = 2N)
    NL.restart_from!(sim_b, state_k, N - k)

    @testset "restart through disk is bit-exact: $(name)" for name in keys(state_fields(sim_a.variables))
        @test bitequal(state_fields(sim_a.variables)[name], state_fields(sim_b.variables)[name])
    end
    @test sim_a.variables.prognostic.clock.time == sim_b.variables.prognostic.clock.time



    ### 2) Negative control: copy! without force_reinitialize! keeps the old linearization (season 7) -> differs
    #   If this ever passes as equal, SW changed how the implicit operators are rebuilt: re-check restart_from!
    @testset "without force_reinitialize! the result differs" begin

        sim_c = restarted_sim(oblw(); season = 7, total_steps = 2N)
        copy!(sim_c.variables, state_k)
        NL.sim_timesteps!(sim_c, N - k)

        @test !bitequal(state_fields(sim_a.variables).grid_T, state_fields(sim_c.variables).grid_T)
    end



    ### 3) Slow reservoirs, clock and scaling survive restart_from! and perturb_grid_field!
    @testset "restart_from! restores reservoirs, clock and scaling" begin

        s   = restart(1, 2)
        sim = restarted_sim(oblw())                                 # at restart (1, 1)
        NL.restart_from!(sim, s, 0)

        slow = (:sst, :soil_T, :soil_moisture)
        ref  = state_fields(s)

        # Non-vacuous: the slow reservoirs of two seasons differ
        @test !bitequal(ref.sst, state_fields(restart(1, 1)).sst)

        # Restored exactly
        for name in slow
            @test bitequal(state_fields(sim.variables)[name], ref[name])
        end
        @test sim.variables.prognostic.clock.time == s.prognostic.clock.time

        # Restart states are stored SCALED (vor, div * radius), so they can be stepped right away
        @test s.prognostic.scale[] == radius
        @test sim.variables.prognostic.scale[] == radius

        # Perturbation (calls initialize!(sim, steps=0) internally) must not reset any of it
        NL.perturb_grid_field!(sim, :temperature; fac_add  = 2f0)
        NL.perturb_grid_field!(sim, :humidity;    fac_mult = 0.2f0, zeromin = true)
        for name in (:soil_T, :soil_moisture)
            @test bitequal(state_fields(sim.variables)[name], ref[name])
        end

        # SST is leapfrogged (npoints, 2): rolled back one level like the atmosphere, NOT reset to climatology
        sst = state_fields(sim.variables).sst
        @test bitequal(sst[:, 1], ref.sst[:, 1])
        @test bitequal(sst[:, 2], ref.sst[:, 1])
        @test maxabs(sst, ref.sst) < 0.5
        @test sim.variables.prognostic.clock.time == s.prognostic.clock.time
        @test sim.variables.prognostic.scale[] == radius
    end



    ### 4) Perturbation lands and survives (step-dimension regression, memory: sw-step-dimension-api)
    #   Measured behaviour (SW 0.22): perturb_grid_field! first calls initialize!(sim, steps=0), which copies
    #   leapfrog level 1 (previous) over level 2 (current) for ALL prognostics and resets the step counter.
    #   The state is thereby consistently rolled back one level; set! then writes the perturbed field to level 1.
    @testset "perturb_grid_field!" begin

        T_grid(sim, l) = plain(sim.variables.grid.temperature)[:, :, l]

        # Zero amplitude: the state is rolled back to the previous level (level 2 := level 1), counter reset
        sim_0 = restarted_sim(oblw())
        T_prev, T_curr = T_grid(sim_0, 1), T_grid(sim_0, 2)
        @test maxabs(T_prev, T_curr) > 0                                   # non-vacuous: levels differ
        NL.perturb_grid_field!(sim_0, :temperature; fac_add = 0f0)
        @test maxabs(T_grid(sim_0, 2), T_prev) < 0.1f0                     # << level difference (~1 K); Robert filter + round trip
        @test sim_0.variables.prognostic.clock.step_counter == 0

        # A constant +5 K offset lands on both levels and survives SW's run! (vs the unperturbed twin)
        sim_p, sim_u = restarted_sim(oblw()), restarted_sim(oblw())
        NL.perturb_grid_field!(sim_p, :temperature; offset = 5f0)
        @test mean(T_grid(sim_p, 1) .- T_prev) ≈ 5 atol = 0.05
        @test mean(T_grid(sim_p, 2) .- T_prev) ≈ 5 atol = 0.05

        run!(sim_p, steps = 4)
        run!(sim_u, steps = 4)
        @test mean(T_grid(sim_p, 2) .- T_grid(sim_u, 2)) > 4
        @test all(isfinite, T_grid(sim_p, 2))

        # Random noise (the production perturbation) survives as well
        sim_r, sim_u = restarted_sim(oblw()), restarted_sim(oblw())
        NL.perturb_grid_field!(sim_r, :temperature; fac_add = 2f0, rng = Xoshiro(7))
        run!(sim_r, steps = 4)
        run!(sim_u, steps = 4)
        @test sqrt(mean(abs2, T_grid(sim_r, 2) .- T_grid(sim_u, 2))) > 0.3
    end



    ### 5) spinup_leapfrog! == SW's own run!
    @testset "spinup_leapfrog!" begin

        # State after the spinup: two steps done, implicit operators built for the leapfrog step 2Δt
        sim = new_sim(oblw())
        NL.spinup_leapfrog!(sim; total_steps = N)
        clock = sim.variables.prognostic.clock
        Δt    = sim.model.time_stepping.Δt

        @test clock.step_counter == 2
        @test SpeedyWeather.time_step(sim.model.time_stepping, clock) == 2Δt
        @test sim.model.implicit.Δt[] == 2Δt

        # spinup_leapfrog! + sim_timesteps! reproduces SW's run! bit by bit (grid temperature is not scaled)
        sim_run = new_sim(oblw())
        run!(sim_run, steps = N)
        NL.sim_timesteps!(sim, N - 2)

        @test bitequal(state_fields(sim.variables).grid_T, state_fields(sim_run.variables).grid_T)
        @test sim.variables.prognostic.clock.time == sim_run.variables.prognostic.clock.time
    end



    ### 6) run! leaves the state unscaled, initialize! rescales it (CLAUDE.md gotcha)
    @testset "run! -> initialize! scaling" begin

        sim = new_sim(oblw())
        run!(sim, steps = 3)

        # run! finalizes: vorticity/divergence are unscaled
        @test sim.variables.prognostic.scale[] == 1
        vor_run = plain(sim.variables.prognostic.vorticity)

        # initialize! scales them by the radius again, so manual stepping is valid
        #   (and copies leapfrog level 1 over level 2, see the perturbation test)
        initialize!(sim; steps = 5)
        vor = plain(sim.variables.prognostic.vorticity)
        @test sim.variables.prognostic.scale[] == radius
        @test vor[:, :, :, 1] ≈ vor_run[:, :, :, 1] .* radius rtol = 1e-5
        @test vor[:, :, :, 2] == vor[:, :, :, 1]
    end
end
