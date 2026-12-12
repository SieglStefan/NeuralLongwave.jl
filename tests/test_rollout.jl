### Rollout tests
###
### The whole produce chain on a tiny dataset: restart state -> raw data -> weather/climate rollout
###         - 1) OBLW weather rollout reproduces its own raw data exactly (zero difference)
###         - 2) A different scheme: deterministic, nonzero error, the same stored reference
###         - 3) Climate leg: deterministic, finite, yearly maps consistent with the drift curves

@isdefined(SG) || include("setup.jl")





@testset "rollout" begin

    # Tiny OBLW raw data trajectory: restart state (1,1), 1 day spinup, 3 days, one state per day
    raw_dir = make_raw_data(mktempdir(); sim_days = 3)

    # Weather leg settings: one start (sample 0), 2 days horizon, fields stored on day 1
    weather = (; raw_dir, trajs = [1], probes = WEATHER_PROBES, horizon_days = 2, n_starts = 1, field_days = [1])



    ### 1) OBLW weather rollout reproduces its own raw data exactly (through generate_rollout, save and load)
    ro_dir = mktempdir()
    summary = generate_rollout(; dir = ro_dir, scheme = oblw(), weather, climate = nothing)
    ro = NL.load(; dir = ro_dir, file = "weather.jld2")

    @testset "OBLW reproduces its reference" begin

        @test summary.weather.n_traj == 1
        @test isnothing(summary.climate)

        # Zero error for every probe, lead time and layer
        table = test_reference(ro)
        @test all(table.n_exact .== table.n_traj)
        for p in ro.probes
            @test all(iszero, ro.scores[p].rmse)
            @test all(iszero, ro.scores[p].maxdiff)
            @test bitequal(ro.field_run[p], ro.field_ref[p])
        end

        # Stored shapes: (lead samples, layers, trajectories), fields (field days, npoints, layers, trajectories)
        @test size(ro.scores.T.rmse) == (2, NLAYERS, 1)
        @test size(ro.field_run.T)   == (1, SG.npoints, NLAYERS, 1)
        @test size(ro.field_run.olw) == (1, SG.npoints, 1, 1)
    end



    ### 2) A different scheme: deterministic, nonzero error, the same stored reference
    @testset "ZeroLW rollout" begin

        ro_z1 = NL.rollout_weather(ZeroLW(); weather...)
        ro_z2 = NL.rollout_weather(ZeroLW(); weather...)

        # Deterministic
        for p in ro_z1.probes
            @test bitequal(ro_z1.scores[p].rmse, ro_z2.scores[p].rmse)
            @test bitequal(ro_z1.field_run[p],   ro_z2.field_run[p])
        end

        # The scheme matters (non-vacuous), and the error grows with lead time
        @test ro_z1.scores.T.rmse[1, end, 1] > 1f-3
        @test ro_z1.scores.T.rmse[2, end, 1] > ro_z1.scores.T.rmse[1, end, 1]

        # The stored reference fields do not depend on the scheme rolled out
        for p in ro_z1.probes
            @test bitequal(ro_z1.field_ref[p], ro.field_ref[p])
        end
    end



    ### 3) Climate leg
    @testset "climate leg" begin

        climate = (;
            spectral_grid  = SG,
            model_type     = PrimitiveWetModel,
            co2            = nothing,
            restart_scheme = RESTART.scheme,
            restart_unit   = RESTART.unit,
            restarts       = [(1, 1)],
            probes         = CLIMATE_PROBES,
            n_years        = 2,
            year_days      = 2,                     # "years" of 2 days (tests only)
            sample_hours   = 24,
            phase_shift    = 0,
            fac_pert_T     = 0f0,
            seed           = 1,
        )

        c1 = NL.rollout_climate(oblw(); climate...)
        c2 = NL.rollout_climate(oblw(); climate...)

        # Survived, finite, deterministic
        @test c1.survived_samples == [c1.n_years * c1.samples_per_year]
        for p in c1.probes
            @test all(isfinite, c1.global_mean[p])
            @test all(isfinite, c1.year_mean[p])
            @test bitequal(c1.global_mean[p], c2.global_mean[p])
            @test bitequal(c1.year_mean[p],   c2.year_mean[p])
        end

        # Yearly map, globally averaged == time average of the global-mean curve over that year
        w   = NL.area_weights(SG)
        spy = c1.samples_per_year
        for year in 1:c1.n_years, k in 1:NLAYERS
            samples = (year - 1) * spy + 1 : year * spy
            @test mean(c1.global_mean.T[samples, k, 1]) ≈ NL.wmean(c1.year_mean.T[year, :, k, 1], w) rtol = 1e-5
        end
    end
end
