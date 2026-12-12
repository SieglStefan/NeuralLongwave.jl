### Unit tests (no time stepping)
###
### Pure functions and conversions
###         - 1) Flux <-> temperature tendency conversion
###         - 2) Online decode! == offline decode
###         - 3) Z-score transformation and stats ordering
###         - 4) Input layout
###         - 5) Loss
###         - 6) Area weights and lon/lat maps

@isdefined(SG) || include("setup.jl")





@testset "units" begin

    # Model for the vertical coordinates, gravity and heat capacity (no simulation needed)
    model = PrimitiveWetModel(SG; radiation = Radiation(SG; longwave = oblw()))
    fac   = NL.flux_to_dT_fac(model)
    n     = NLAYERS



    ### 1) Flux <-> temperature tendency conversion
    @testset "flux_to_dT_fac" begin

        g, cp = model.planet.gravity, model.atmosphere.heat_capacity
        Δσ    = model.geometry.vertical_coordinates.σ_thickness

        # Layer thicknesses add up to the whole column
        @test sum(Δσ) ≈ 1 rtol = 1e-5

        # fac = g / (cp Δσ)  =>  Σ 1/fac = cp/g Σ Δσ = cp/g
        @test length(fac) == n
        @test all(fac .> 0)
        @test sum(1 ./ fac) ≈ cp / g rtol = 1e-5
    end


    @testset "reconstruct_net_flux <-> FluxOutput decode" begin

        # Random tendencies [K/s], OLR [W/m²], surface pressure [Pa] and upward surface flux [W/m²]
        rng = Xoshiro(1)
        npoints, n_states = 5, 3
        dT   = 1f-5 .* randn(rng, Float32, npoints, n, n_states)
        olw  = 200f0 .+ 50f0 .* rand(rng, Float32, npoints, n_states)
        ps   = 9f4 .+ 1f4 .* rand(rng, Float32, npoints, n_states)
        slwu = 350f0 .+ 50f0 .* rand(rng, Float32, npoints, n_states)

        F = NL.reconstruct_net_flux(dT, olw, ps, fac)

        # Top interface is the OLR
        @test size(F) == (npoints, n + 1, n_states)
        @test F[:, 1, :] == olw

        # Differencing the fluxes gives the tendencies back: dT[k] = fac[k] / ps * (F[k+1] - F[k])
        dT_back = similar(dT)
        for s in 1:n_states, ij in 1:npoints, k in 1:n
            dT_back[ij, k, s] = fac[k] / ps[ij, s] * (F[ij, k+1, s] - F[ij, k, s])
        end
        @test dT_back ≈ dT rtol = 1e-3

        # FluxOutput decode (offline) of the same fluxes gives the same tendencies and fluxes
        s = 1
        Y   = permutedims(F[:, :, s])                                   # (n+1, npoints)
        col = (; T_prof = zeros(Float32, n, npoints), ps = ps[:, s], slwu = slwu[:, s])
        out = NL.decode(FluxOutput(), Y, col, (; flux_to_dT = fac))

        @test out.dT ≈ permutedims(dT[:, :, s]) rtol = 1e-3
        @test out.olw == olw[:, s]
        @test out.slwd ≈ slwu[:, s] .- F[:, end, s]

        # RelFluxOutput of the same fluxes as fractions of slwu gives the same tendencies and fluxes
        out_rel = NL.decode(RelFluxOutput(), Y ./ reshape(slwu[:, s], 1, :), col, (; flux_to_dT = fac))
        @test out_rel.dT   ≈ out.dT   rtol = 1e-4
        @test out_rel.olw  ≈ out.olw  rtol = 1e-5
        @test out_rel.slwd ≈ out.slwd rtol = 1e-4
    end



    ### 2) Online decode! (one column, used in SW) == offline decode (matrix, used in offline training)
    @testset "decode! == decode ($(of_name))" for of_name in keys(OUTPUT_FORMS)

        of  = OUTPUT_FORMS[of_name]
        rng = Xoshiro(2)
        N   = 4

        # Output vector length of the form
        n_out = of isa DirectOutput ? n + 2 :
                of isa Union{FluxOutput, RelFluxOutput} ? n + 1 : 2n + 6

        # Random outputs, columns and constants
        Y      = randn(rng, Float32, n_out, N)
        T_prof = 200f0 .+ 100f0 .* rand(rng, Float32, n, N)
        ps     = 9f4 .+ 1f4 .* rand(rng, Float32, N)
        slwu   = 350f0 .+ 50f0 .* rand(rng, Float32, N)
        consts = of isa Union{LinearOutput, PlanckOutput} ?
            (; center = (; T = fill(NL.pred(of, 250f0), n)), flux_to_dT = fac) :
            (; center = nothing, flux_to_dT = fac)

        # Offline decode of all columns at once
        out = NL.decode(of, Y, (; T_prof, ps, slwu), consts)

        # Online decode! column by column, onto a small nonzero tendency (decode! must ADD, not overwrite)
        for j in 1:N
            dT0 = fill(1f-7, n)
            dT  = copy(dT0)
            olw, slwd = NL.decode!(of, dT, view(Y, :, j), (; T_prof = view(T_prof, :, j), ps = ps[j], slwu = slwu[j]), consts)

            @test dT .- dT0 ≈ out.dT[:, j] rtol = 1e-4
            @test olw  ≈ out.olw[j]  rtol = 1e-4
            @test slwd ≈ out.slwd[j] rtol = 1e-4
        end
    end



    ### 3) Z-score transformation and stats ordering
    @testset "zscore" begin

        # Round trip
        rng = Xoshiro(3)
        x, μ, σ = randn(rng, Float32, 7), randn(rng, Float32, 7), 1f0 .+ rand(rng, Float32, 7)
        @test NL.inv_zscore(NL.zscore(x, μ, σ), μ, σ) ≈ x

        # Stats file, read directly (independent of collect_zscore)
        data   = NL.load(; dir = zscore_dir(ZSCORE...), file = "zscore.jld2")
        layout = NL.input_layout(NL.input_spec(INPUT_NAMES), n)

        # Inputs: every slice holds the stats of its own name
        zs = test_emulator(:mlp, :linear).zscore
        @test length(zs.input_mean) == NL.n_inputs(NL.input_spec(INPUT_NAMES), n)
        for name in INPUT_NAMES
            @test zs.input_mean[layout[name]] == Float32[data.fields[name].mean...]
            @test zs.input_std[layout[name]]  == Float32[data.fields[name].std...]
        end

        # LinearOutput Y-ordering trap: the positions decode! reads must hold the matching coefficient stats
        #   dT: Y[1:n] = t1, Y[n+1:2n] = t2,  olw: Y[2n+1:2n+3] = o1..o3,  slwd: Y[2n+4:2n+6] = s1..s3
        for (group, of) in ((:linear, LinearOutput()), (:planck, PlanckOutput()))
            zs = NL.ZScoreStats(ZSCORE.zscore_scheme, ZSCORE.zscore_unit, NL.input_spec(INPUT_NAMES), of)
            c  = data[group]
            @test length(zs.output_mean) == 2n + 6
            @test zs.output_mean[1:n]      == Float32[c.t1.mean...]
            @test zs.output_mean[n+1:2n]   == Float32[c.t2.mean...]
            @test zs.output_mean[2n+1:2n+3] == Float32.([c.o1.mean[1], c.o2.mean[1], c.o3.mean[1]])
            @test zs.output_mean[2n+4:2n+6] == Float32.([c.s1.mean[1], c.s2.mean[1], c.s3.mean[1]])
            @test zs.center.T == Float32[c.center.T...]
        end

        # Direct and Flux output lengths
        @test length(NL.ZScoreStats(ZSCORE.zscore_scheme, ZSCORE.zscore_unit, NL.input_spec(Symbol[]), DirectOutput()).output_mean) == n + 2
        @test length(NL.ZScoreStats(ZSCORE.zscore_scheme, ZSCORE.zscore_unit, NL.input_spec(Symbol[]), FluxOutput()).output_mean)   == n + 1

        # RelFluxOutput: per-interface stats of F/slwu, NOT pooled even for the BiRNN (pooled = true)
        zs_rel = NL.ZScoreStats(ZSCORE.zscore_scheme, ZSCORE.zscore_unit, NL.input_spec(Symbol[]), RelFluxOutput(); pooled = true)
        stats  = NL.load(; dir = zscore_dir(ZSCORE.zscore_scheme, ZSCORE.zscore_unit), file = "zscore.jld2")
        @test zs_rel.output_mean == Float32[stats.fields.F_rel.mean...]
        @test zs_rel.output_std  == Float32[stats.fields.F_rel.std...]
    end



    ### 4) Input layout
    @testset "input layout" begin

        spec = NL.input_spec(INPUT_NAMES)
        @test NL.input_layout(spec, n) == (; T = 1:n, sinlat2 = n+1:n+1, ps = n+2:n+2, Usfc = n+3:n+3)
        @test NL.n_inputs(spec, n) == n + 3

        # All inputs: the slices tile 1:n_inputs without gaps or overlaps
        layout = NL.input_layout(NL.INPUTS, n)
        @test reduce(vcat, collect.(values(layout))) == 1:NL.n_inputs(NL.INPUTS, n)
    end



    ### 5) Loss
    @testset "loss" begin

        N  = 6
        lc = LossConfig((; olw = 1f0, dT = 0.5f0), (; olw = 2f0, dT = fill(3f0, n)), ones(Float32, 1, N))

        # Residual of exactly one normalization unit everywhere -> loss = sum of the weights
        res = (; olw = fill(2f0, 1, N), dT = fill(3f0, n, N))
        @test NL.loss(res, lc) ≈ 1.5f0

        # Zero residuals -> zero loss
        @test NL.loss(map(zero, res), lc) == 0

        # Area weights weight the samples
        lc2 = LossConfig(lc.loss_weights, lc.norm_weights, reshape(Float32[2, 0, 1, 1, 1, 1], 1, :))
        res2 = (; olw = reshape(Float32[2, 100, 0, 0, 0, 0], 1, :), dT = zeros(Float32, n, N))
        @test NL.loss(res2, lc2) ≈ 2f0 / N
    end



    ### 6) Area weights and lon/lat maps
    @testset "area weights" begin

        w   = NL.area_weights(SG)
        lat = model.geometry.latds

        @test length(w) == SG.npoints
        @test mean(w) ≈ 1 rtol = 1e-5
        @test w ≈ reverse(w)                                        # north/south symmetric

        # Exact sphere integrals: mean(sin(lat)) = 0, mean(sin²(lat)) = 1/3
        @test mean(w .* sind.(lat))    ≈ 0     atol = 1e-4
        @test mean(w .* sind.(lat).^2) ≈ 1/3   atol = 2e-3
    end


    @testset "lonlat_matrix" begin

        lat, lon = model.geometry.latds, model.geometry.londs

        # Latitude field: every column (one latitude) is constant and equals its latitude
        lons, lats, M = NL.lonlat_matrix(Float32.(lat), SG.grid)
        @test size(M) == (length(lons), length(lats))
        @test maxabs(M, repeat(permutedims(Float32.(lats)), length(lons))) < 1e-2

        # Longitudes shifted to [-180, 180] and sorted
        @test issorted(lons)
        @test -180 <= first(lons) && last(lons) <= 180

        # Longitude fields: sin and cos catch a shift (error ~2) or a mirror (sin flips sign)
        _, _, Mc = NL.lonlat_matrix(Float32.(cosd.(lon)), SG.grid)
        _, _, Ms = NL.lonlat_matrix(Float32.(sind.(lon)), SG.grid)
        @test maxabs(Mc, repeat(Float32.(cosd.(lons)), 1, length(lats))) < 0.2
        @test maxabs(Ms, repeat(Float32.(sind.(lons)), 1, length(lats))) < 0.2
    end
end
