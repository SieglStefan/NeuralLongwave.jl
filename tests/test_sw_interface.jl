### SpeedyWeather interface tests
###
### Pins down every SpeedyWeather internal the package reads or writes. These break first when
### SpeedyWeather changes, so a failure here means: check the SW changelog before trusting any result.
###         - 1) Variable shapes (step dimensions)
###         - 2) Time levels (which step the emulator, the loss and the probes read)
###         - 3) Emulator inputs == what OBLW reads
###         - 4) OBLW tendencies, units and flux closure
###         - 5) Flux conversion vs SW's own and emulator initialization
###         - 6) ZeroLW
###         - 7) Loss seed == gradient of the loss

@isdefined(SG) || include("setup.jl")





@testset "SW interface" begin

    # OBLW simulation at a restart state, a few steps in (so both leapfrog levels differ)
    sim = restarted_sim(oblw())
    NL.sim_timesteps!(sim, 3)

    vars, model = sim.variables, sim.model
    TS      = model.time_stepping
    target  = model.radiation.longwave
    em      = ZeroLW()                                  # any AbstractEmulatorLW, for dispatch only
    npoints = SG.npoints
    n       = NLAYERS



    ### 1) Variable shapes (step dimensions)
    @testset "variable shapes" begin

        # Grid prognostics: (npoints, nlayers, 2 leapfrog levels)
        @test size(vars.grid.temperature) == (npoints, n, 2)
        @test size(vars.grid.humidity)    == (npoints, n, 2)

        # Soil temperature: dimension 2 is the SOIL LAYER, not a step (read as [ij, 1], memory: sw-step-dimension-api)
        @test size(vars.prognostic.land.soil_temperature) == (npoints, 2, 1)   # SW 0.23: (point, soil layer, step)

        # SST level read by a parameterization is one value per column
        @test length(SpeedyWeather.get_prognostic_step(vars.prognostic.ocean.sea_surface_temperature, TS, target)) == npoints

        # Parameterization variables have no steps
        for name in (:outgoing_longwave, :surface_longwave_down, :surface_longwave_up, :surface_pressure)
            @test size(getproperty(vars.parameterizations, name)) == (npoints,)
        end
        @test size(vars.parameterizations.ocean.surface_longwave_up) == (npoints,)
        @test size(vars.parameterizations.land.surface_longwave_up)  == (npoints,)

        # Surface pressure in Pa (not log(ps), not hPa)
        ps = plain(vars.parameterizations.surface_pressure)
        @test all(4f4 .< ps .< 1.1f5)

        # Land fraction in [0, 1]
        @test all(0 .<= plain(model.land_sea_mask.land_fraction) .<= 1)
    end



    ### 2) Time levels
    @testset "time levels" begin

        T = vars.grid.temperature

        # The emulator reads the same levels as SW's own longwave scheme (catches SW special-casing its own schemes)
        for var in (vars.grid.temperature, vars.grid.humidity, vars.prognostic.ocean.sea_surface_temperature)
            @test SpeedyWeather.which_prognostic_step(var, TS, em) == SpeedyWeather.which_prognostic_step(var, TS, target)
        end
        dTdt = vars.tendencies.grid.temperature
        @test SpeedyWeather.which_tendency_step(dTdt, TS, em) == SpeedyWeather.which_tendency_step(dTdt, TS, target)

        # Parameterizations read the PREVIOUS level (1), get_step (loss, probes, perturbation) the CURRENT one (last)
        @test SpeedyWeather.which_prognostic_step(T, TS, em) == 1
        @test plain(SpeedyWeather.get_step(T)) == plain(T)[:, :, end]
        @test maxabs(plain(T)[:, :, 1], plain(T)[:, :, 2]) > 0                          # non-vacuous: levels differ

        # Probes read the current level
        @test plain(PROBES.T.func(vars)) == plain(SpeedyWeather.get_step(T))
        @test size(PROBES.T.func(vars)) == (npoints, n)
        @test plain(PROBES.olw.func(vars)) == plain(vars.parameterizations.outgoing_longwave)
    end



    ### 3) Emulator inputs == what OBLW reads
    @testset "fill_inputs! reads the OBLW inputs" begin

        layout = NL.input_layout(NL.INPUTS, n)
        X      = zeros(Float32, NL.n_inputs(NL.INPUTS, n))
        σ      = model.atmosphere.stefan_boltzmann

        # Levels OBLW reads
        T   = SpeedyWeather.get_prognostic_step(vars.grid.temperature, TS, target)
        q   = SpeedyWeather.get_prognostic_step(vars.grid.humidity, TS, target)
        sst = SpeedyWeather.get_prognostic_step(vars.prognostic.ocean.sea_surface_temperature, TS, target)

        for ij in (1, npoints ÷ 3, npoints ÷ 2, npoints)

            NL.fill_inputs!(X, NL.INPUTS, ij, vars, model, em)

            lst = vars.prognostic.land.soil_temperature[ij, 1]
            lf  = model.land_sea_mask.land_fraction[ij]
            U_s = isfinite(sst[ij]) ? sst[ij]^4 : 0f0
            U_l = isfinite(lst)     ? lst^4     : 0f0

            @test X[layout.T]       == T[ij, :]
            @test X[layout.log10q]  ≈  log10.(q[ij, :] .+ 1f-7)
            @test isequal(X[layout.sst][1], sst[ij])
            @test isequal(X[layout.lst][1], lst)
            @test X[layout.lf][1]      == lf
            @test X[layout.sinlat2][1] ≈  sind(model.geometry.latds[ij])^2
            @test X[layout.ps][1]      == vars.parameterizations.surface_pressure[ij]
            @test X[layout.Usfc][1]    ≈  σ * (lf * U_l + (1 - lf) * U_s)
        end
    end



    ### 4) OBLW tendencies, units and flux closure
    @testset "OBLW tendencies and flux closure" begin

        dTdt = SpeedyWeather.get_tendency_step(vars.tendencies.grid.temperature, TS, target)

        # Targets of every column, exactly as derive_column_io extracts them
        dT   = zeros(Float32, npoints, n, 1)
        olw  = zeros(Float32, npoints, 1)
        slwd = zeros(Float32, npoints, 1)
        slwu = zeros(Float32, npoints, 1)
        for ij in 1:npoints
            olw[ij, 1], slwd[ij, 1], slwu[ij, 1] = NL.fill_targets!(view(dT, ij, :, 1), ij, vars, model)
        end

        # OBLW ADDS its tendency (SW convention the emulator follows): start from c, the increment is the target
        rng = Xoshiro(5)
        for ij in (1, npoints ÷ 2, npoints)
            c = 1f-6 .* randn(rng, Float32, n)
            dTdt[ij, :] .= c
            SpeedyWeather.parameterization!(ij, vars, target, model)
            @test dTdt[ij, :] .- c ≈ dT[ij, :, 1] rtol = 1e-4
        end

        # Units: K/s (LW heating is O(1 K/day) = O(1e-5 K/s)), fluxes in W/m²
        @test 0 < maximum(abs, dT) < 1f-3
        @test all(50 .< olw .< 400)
        @test all(slwd .>= 0)

        # Net fluxes reconstructed from the tendencies close at the surface: F[end] = slwu - slwd
        ps = reshape(plain(vars.parameterizations.surface_pressure), :, 1)
        F  = NL.reconstruct_net_flux(dT, olw, ps, NL.flux_to_dT_fac(model))
        @test maximum(abs, F[:, end, 1] .- (slwu[:, 1] .- slwd[:, 1])) < 0.1
    end



    ### 5) Flux conversion vs SW's own and emulator initialization
    @testset "flux_to_dT_fac vs SW flux_to_tendency" begin

        fac = NL.flux_to_dT_fac(model)
        cp  = model.atmosphere.heat_capacity

        # SW: tendency = g * flux / Δp_k   with flux = F / cp   (ours: fac[k] / ps * F)
        for ps in (5f4, 1f5), k in 1:n
            @test fac[k] / ps ≈ SpeedyWeather.flux_to_tendency(1f0 / cp, ps, k, model) rtol = 1e-5
        end
    end


    @testset "SW initializes the emulator (flux_to_dT)" begin

        # initialize!(model) must call initialize!(emulator, model), else FluxOutput tendencies are silently zero
        for emulator in (:const, :mlp)
            sim_em = new_sim(test_emulator(emulator, :flux))
            @test sim_em.model.radiation.longwave.flux_to_dT == NL.flux_to_dT_fac(sim_em.model)
            @test all(sim_em.model.radiation.longwave.flux_to_dT .> 0)
        end
    end



    ### 6) ZeroLW
    @testset "ZeroLW" begin

        sim_z = restarted_sim(ZeroLW())
        NL.sim_timesteps!(sim_z, 2)
        v = sim_z.variables

        # Zero fluxes after stepping
        @test all(iszero, plain(v.parameterizations.outgoing_longwave))
        @test all(iszero, plain(v.parameterizations.surface_longwave_down))
        @test all(iszero, plain(v.parameterizations.surface_longwave_up))

        # Zero tendency increment
        dT = ones(Float32, n)
        NL.fill_targets!(dT, 1, v, sim_z.model)
        @test all(iszero, dT)
    end



    ### 7) Loss seed == gradient of the loss (the AD seed must match the returned loss)
    @testset "seed_loss == gradient of loss_online" begin

        # Target = the OBLW state, emulator = a perturbed copy
        rng    = Xoshiro(6)
        vars_t = vars
        vars_e = deepcopy(vars_t)
        SpeedyWeather.get_step(vars_e.grid.temperature).data     .+= randn(rng, Float32, npoints, n)
        vars_e.parameterizations.outgoing_longwave.data          .+= 5f0 .* randn(rng, Float32, npoints)
        vars_e.parameterizations.surface_longwave_down.data      .+= 5f0 .* randn(rng, Float32, npoints)

        lc = LossConfig(;
            spectral_grid = SG, ZSCORE...,
            n_seg_0       = 10,
            dt_sec        = model.time_stepping.Δt,
            loss_weights  = (; T = 1f0, olw = 0.5f0, slwd = 2f0),
        )

        # Seed of the AD, as used by autodiff_gradients
        sims  = (; emulator = (; variables = vars_e), target = (; variables = vars_t))
        bvars = NL.seed_loss((; loss_config = lc), sims, deepcopy(vars_e))

        # The same loss on plain arrays
        fields(v) = (plain(SpeedyWeather.get_step(v.grid.temperature)),
                     plain(v.parameterizations.outgoing_longwave),
                     plain(v.parameterizations.surface_longwave_down))
        Tt, ot, st = fields(vars_t)
        Te, oe, se = fields(vars_e)
        loss_plain(T, o, s) = NL.loss((; T = T .- Tt, olw = o .- ot, slwd = s .- st), lc)

        # loss_online is exactly this loss, and zero for identical states
        @test NL.loss_online(vars_e, vars_t, lc) ≈ loss_plain(Te, oe, se) rtol = 1e-5
        @test NL.loss_online(vars_t, vars_t, lc) == 0

        # Seed == Enzyme gradient of the loss
        gT, go, gs = Enzyme.gradient(Enzyme.Reverse, Const(loss_plain), Te, oe, se)
        @test plain(SpeedyWeather.get_step(bvars.grid.temperature))      ≈ gT rtol = 1e-4
        @test plain(bvars.parameterizations.outgoing_longwave)          ≈ go rtol = 1e-4
        @test plain(bvars.parameterizations.surface_longwave_down)      ≈ gs rtol = 1e-4
    end
end
