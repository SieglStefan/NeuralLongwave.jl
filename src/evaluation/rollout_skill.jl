### Rollout skill
###
### Plots of skill tables (weather_table, climate_table, timing_table), one row per unit:
###         - plot_skill_plane:     one column of a table against one column of another table (e.g. weather RMSE vs. runtime)
###         - plot_forest:          columns of one table, one row per unit, with their intervals
###
### Uncertainty of a column col is found by convention: <col>_lo / <col>_hi (interval bounds) or <col>_se (± standard error)






# Distances (lower, upper) of the error bar of a column in a table row, (0, 0) if the table has none
function error_bar(row, col)

    lo, hi, se = Symbol(col, :_lo), Symbol(col, :_hi), Symbol(col, :_se)

    hasproperty(row, lo) && return (row[col] - row[lo], row[hi] - row[col])
    hasproperty(row, se) && return (row[se], row[se])

    return (0.0, 0.0)
end



# One column of a table against one column of another table, one marker per unit (lower left = better)
#   - the units are the ones of xtable, every one of them has to be in ytable
#   - e.g. plot_skill_plane(wt, tt)                                  weather RMSE vs. runtime
#          plot_skill_plane(wt, ct; y = :rmsb_T)                     weather RMSE vs. climate RMSB
#   - xref / yref: dashed reference lines, e.g. yref = (; OBLW = 1.0) or xref = (; floor = floor_rmsb)
#   - marker: black cross on top = a trajectory died (a column dead in xtable or ytable)
function plot_skill_plane(
    xtable,                                 # table of the x-axis (e.g. weather_table)
    ytable;                                 # table of the y-axis (e.g. timing_table or climate_table)
    x      = :weather_rmse,                 # column of xtable
    y      = :sweep_ratio,                  # column of ytable
    xref   = (;),                           # dashed vertical reference lines, (; name = value)
    yref   = (;),                           # dashed horizontal reference lines, (; name = value)
    looks  = nothing,                       # appearance per unit (group joins units with a thin line)
    xlabel = column_label(x),               # axis labels
    ylabel = column_label(y),
    title  = "",                            # figure title
    style  = (;),                           # entries of skill_style() to change
)

    # Full style and figure
    style     = checked_merge(skill_style(), style)
    n_entries = n_legend_entries(looks, xtable.unit)
    fig       = new_figure(style, 1; title, n_entries)

    # One panel, y on a log axis if set (0.5 and 2 are equally far from 1)
    ax = panel(fig, style, 1, 1; xlabel, ylabel, yscale = style.y_log ? log10 : identity)
    !isnothing(style.xlim) && xlims!(ax, style.xlim...)
    !isnothing(style.ylim) && ylims!(ax, style.ylim...)

    # Reference lines
    for value in values(xref)
        vlines!(ax, [value]; color = :gray, linestyle = :dash, linewidth = style.linewidth / 2)
    end
    for value in values(yref)
        hlines!(ax, [value]; color = :gray, linestyle = :dash, linewidth = style.linewidth / 2)
    end


    # Position, error bars and look of every unit
    points = map(enumerate(xtable.unit)) do (i_unit, unit)

        # Rows of the unit in both tables
        i_y = findfirst(==(unit), ytable.unit)
        isnothing(i_y) && error("Unit $(unit) is not in the y table!")
        row_x, row_y = xtable[i_unit, :], ytable[i_y, :]

        return (; x    = row_x[x],
                  y    = row_y[y],
                  x_err = error_bar(row_x, x),
                  y_err = error_bar(row_y, y),
                  dead = (hasproperty(row_x, :dead) && row_x.dead) || (hasproperty(row_y, :dead) && row_y.dead),
                  look = look_of(looks, unit, i_unit, style))
    end


    # Thin line through every group, in the order of the table
    groups = unique(filter(!isnothing, [p.look.group for p in points]))
    for group in groups
        members = filter(p -> p.look.group == group, points)
        color   = something(style.trace_color, first(members).look.color)
        lines!(ax, [p.x for p in members], [p.y for p in members];
               color = (color, style.trace_alpha), linewidth = style.trace_width)
    end

    # One marker per unit, with error bars in both directions
    for p in points

        if style.errorbars
            errorbars!(ax, [p.x], [p.y], [p.x_err[1]], [p.x_err[2]]; direction = :x, color = p.look.color)
            errorbars!(ax, [p.x], [p.y], [p.y_err[1]], [p.y_err[2]]; direction = :y, color = p.look.color)
        end

        # Marker of the unit
        scatter!(ax, [p.x], [p.y]; marker = p.look.marker, markersize = p.look.markersize,
                 color = p.look.color, label = p.look.label)

        # Black cross on top if a trajectory died
        p.dead && scatter!(ax, [p.x], [p.y]; color = :black, marker = :xcross, markersize = p.look.markersize)
    end

    # Add legend and title to the figure
    add_legend!(fig, ax, style, 1, n_entries)
    add_title!(fig, style, title)

    return fig
end



# Forest plot: columns of one table, one panel per column, one row per unit (the first on top)
#   - dot: the value, bar: its interval (<col>_lo / <col>_hi or ± <col>_se)
#   - e.g. plot_forest(ct; columns = (:bias_T, :rmsb_T)) with the noise floor as the first row of ct
function plot_forest(
    table;                                  # table with a unit column (e.g. climate_table)
    columns = (:bias_T, :rmsb_T),           # one panel each
    zero_line = true,                       # dashed line at 0
    looks   = nothing,                      # appearance per unit
    title   = "",                           # figure title
    style   = (;),                          # entries of forest_style() to change
)

    # Full style and figure
    style    = checked_merge(forest_style(), style)
    n_panels = length(columns)
    fig      = new_figure(style, n_panels; title)

    # One row per unit, the first one on top
    units = table.unit
    rows  = collect(length(units):-1:1)


    # One panel per column
    for (i_panel, col) in enumerate(columns)

        # Define panel, unit names only on the first one
        ax = panel(fig, style, i_panel, n_panels; xlabel = column_label(col),
                   yticks = (rows, unit_names(looks, units)), yticklabelsvisible = i_panel == 1)
        ylims!(ax, 0.5, length(units) + 0.5)
        zero_line && vlines!(ax, [0]; color = :gray, linestyle = :dash, linewidth = style.linewidth / 2)

        # One dot with its interval per unit
        for (i_unit, unit) in enumerate(units)
            row  = table[i_unit, :]
            look = look_of(looks, unit, i_unit, style)
            lo, hi = error_bar(row, col)

            errorbars!(ax, [row[col]], [rows[i_unit]], [lo], [hi]; direction = :x, color = look.color,
                       linewidth = style.linewidth, whiskerwidth = 8)
            scatter!(ax, [row[col]], [rows[i_unit]]; color = look.color, marker = look.marker,
                     markersize = look.markersize)
        end
    end

    # Add title to the figure (units are on the y-axis, no legend)
    add_title!(fig, style, title)

    return fig
end
