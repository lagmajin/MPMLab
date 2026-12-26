# Validate all 13 runs before writing a compact table. No package dependencies.
function summarize(path)
    lines = readlines(path)
    fields = Symbol.(split(strip(first(lines), '\ufeff'), ','))
    short = length(lines) == 1 + 4*40
    @assert short || length(lines) == 1 + 13*40
    clearance = :clear_rising in fields
    println("material,kick,dx_mm,steps,hold_mm,residual_mm,plastic_pct,h,capped_pct,peak_y_mm,peak_raised,peak_detached,peak_rising,peak_clear,solve_s,total_s")
    for k in 0:(short ? 3 : 12)
        name = k == 12 ? "no_hardening" : ("sand","fresh","packed","wet")[1+k%4]
        kick = short ? 2 : k == 12 ? 0 : k÷4
        rows = map(lines[2+40k:41+40k]) do line
            cols = split(line, ',')
            @assert cols[1] == name
            vals = parse.(Float64,cols[2:end])
            @assert all(isfinite, vals)
            NamedTuple{Tuple(fields[2:end])}(Tuple(vals))
        end
        for (j,r) in enumerate(rows)
            @assert r.frame == j-1 && r.kick == kick
            @assert r.dx_mm in (4,8) && r.particles == 768000/(r.dx_mm/4)^3
            @assert 0 <= r.rising_detached <= r.detached <= r.raised <= r.particles
            if clearance
                @assert 0 <= r.clear_rising <= r.rising_detached
            end
            @assert 0 <= r.capped_pct <= 100 && r.total_s >= r.solve_s
            @assert j == 1 || r.steps > rows[j-1].steps
            @assert 0 <= r.h <= exp(1.5)+1e-4
            if k == 12
                @assert r.h == 1 && r.capped_pct == 0
            end
        end
        @assert abs(rows[1].heel_mm) < 1
        r = last(rows)
        @assert rows[20].heel_mm > 0 && r.heel_mm > 0
        peak(key) = maximum(getproperty.(rows,key))
        snow = name != "sand"
        println(join((name,kick,Int(r.dx_mm),Int(r.steps),rows[20].heel_mm,r.heel_mm,
            snow ? r.plastic_pct : "",snow ? r.h : "",snow ? r.capped_pct : "",
            peak(:max_y_mm),Int(peak(:raised)),Int(peak(:detached)),Int(peak(:rising_detached)),
            clearance ? Int(peak(:clear_rising)) : "",r.solve_s,r.total_s),","))
    end
end
summarize(only(ARGS))
