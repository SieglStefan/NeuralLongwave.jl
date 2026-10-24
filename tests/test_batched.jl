### Batched inference tests
###
### BatchedLW must give the same outputs as the per-column NeuralLW (up to Float32 round-off)
###         - 1) Fused matrix LSTM cell == vector LSTM cell
###         - 2) Batched hooks == per-column hook (every NeuralLW output form and architecture)
###         - 3) One full timestep: batched simulation == per-column simulation

@isdefined(SG) || include("setup.jl")





@testset "batched inference" begin

    # Neural emulators only (ConstLW is never batched)
    neural_configs = filter(c -> first(c) !== :const, EMULATOR_CONFIGS)



    ### 1) Fused matrix LSTM cell == vector LSTM cell
    @testset "fused LSTM cell == vector cell" begin

        em = test_emulator(:lstm, :flux)
        cell, ps, st = em.nn.cell_up, em.ps.cell_up, em.st.cell_up

        # Random layer features and carries of 5 columns
        w      = em.arch_config.width
        n_feat = cell.dense.in_dims - w
        x      = randn(Xoshiro(3), Float32, n_feat, 5)
        carry  = randn(Xoshiro(4), Float32, 2w, 5)

        # Matrix (fused) step vs vector step column by column
        matrix_step = NL.step_cell(cell, x, carry, ps, st)
        vector_step = reduce(hcat, [NL.step_cell(cell, x[:, j], carry[:, j], ps, st) for j in 1:5])

        @test maxabs(matrix_step, vector_step) < 1f-5
    end



    ### 2) Batched hooks == per-column hook
    @testset "batched == per column: $(emulator) + $(of_name)" for (emulator, of_name) in neural_configs

        em  = test_emulator(emulator, of_name)
        sim = restarted_sim(em)
        NL.sim_timesteps!(sim, 1)

        vars, model = sim.variables, sim.model
        dTdt = SpeedyWeather.get_tendency_step(vars.tendencies.grid.temperature, model.time_stepping, em)
        outputs() = (plain(dTdt), plain(vars.parameterizations.outgoing_longwave), plain(vars.parameterizations.surface_longwave_down))

        # Per-column path
        dTdt .= 0
        for ij in 1:SG.npoints
            SpeedyWeather.parameterization!(ij, vars, em, model)
        end
        out_column = outputs()

        # Batched path: global hook, then the column hooks
        b = BatchedLW(em, SG)
        dTdt .= 0
        SpeedyWeather.parameterization!(vars, b, model)
        for ij in 1:SG.npoints
            SpeedyWeather.parameterization!(ij, vars, b, model)
        end
        out_batched = outputs()

        for (x, y) in zip(out_batched, out_column)
            @test relerr(x, y) < 1f-5
        end
    end



    ### 3) One full timestep inside SpeedyWeather
    @testset "batched simulation == per-column simulation: $(emulator)" for emulator in (:mlp, :lstm)

        em = test_emulator(emulator, :flux)
        sim_column  = restarted_sim(em)
        sim_batched = restarted_sim(BatchedLW(em, SG))

        NL.sim_timesteps!(sim_column, 1)
        NL.sim_timesteps!(sim_batched, 1)

        @test relerr(sim_batched.variables.grid.temperature, sim_column.variables.grid.temperature) < 1f-5
        @test relerr(sim_batched.variables.parameterizations.outgoing_longwave,
                     sim_column.variables.parameterizations.outgoing_longwave) < 1f-5
    end
end
