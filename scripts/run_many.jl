### Several tasks of one stage in ONE Julia session (shared compilation), e.g. UNITS = "0:5"
for t in eval(Meta.parse(ENV["UNITS"]))
    ENV["UNIT"] = string(t)
    include(joinpath(@__DIR__, "run.jl"))
end